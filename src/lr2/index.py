from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from .utils import read_jsonl, sha256_file, write_json, append_jsonl


def _get_tokenizer(model):
    tok = getattr(model, "tokenizer", None)
    if tok is None and len(model):
        tok = getattr(model[0], "tokenizer", None)
    if tok is None:
        raise RuntimeError("Cannot access the sentence-transformer tokenizer to measure truncation.")
    return tok


def document_text(doc):
    title = str(doc.get("title", "") or "")
    abstract = doc.get("abstract", []) or []
    if isinstance(abstract, str):
        abstract = [abstract]
    return title + "\n" + " ".join(str(s) for s in abstract)


def build_index(config, force=False):
    corpus_path = Path("data/corpus.jsonl")
    if not corpus_path.exists():
        raise FileNotFoundError("data/corpus.jsonl not found; run python prepare_data.py first")
    out = Path("index"); out.mkdir(parents=True, exist_ok=True)
    vectors_path = out / "vectors.npy"
    if vectors_path.exists() and not force:
        raise FileExistsError("index/vectors.npy already exists; use --force to rebuild")

    docs = read_jsonl(corpus_path)
    texts = [document_text(d) for d in docs]
    model_name = config["retrieval"]["model"]
    revision = config["retrieval"].get("revision", "main")
    device = config["retrieval"].get("device", "cpu")
    if device != "cpu":
        raise ValueError("The LR2 specification requires sentence-transformers on CPU; set retrieval.device=cpu")
    model = SentenceTransformer(model_name, revision=revision, device="cpu")
    max_len = int(config["retrieval"].get("max_seq_length", 512))
    model.max_seq_length = max_len
    tokenizer = _get_tokenizer(model)

    raw_lens = []
    for txt in texts:
        ids = tokenizer(txt, add_special_tokens=True, truncation=False)["input_ids"]
        raw_lens.append(len(ids))
    truncated = sum(n > max_len for n in raw_lens)
    start = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=int(config["retrieval"].get("batch_size", 64)),
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=bool(config["retrieval"].get("normalize_embeddings", True)),
        device="cpu",
    ).astype(np.float32)
    encode_seconds = time.perf_counter() - start
    if embeddings.ndim != 2 or embeddings.shape[0] != len(docs):
        raise RuntimeError(f"Unexpected embedding matrix shape {embeddings.shape}")
    np.save(vectors_path, embeddings)
    vec_hash = sha256_file(vectors_path)

    with open(out / "doc_map.jsonl", "w", encoding="utf-8") as f_map, open(out / "documents.jsonl", "w", encoding="utf-8") as f_docs:
        for i, d in enumerate(docs):
            doc_id = str(d["doc_id"])
            f_map.write(json.dumps({"row": i, "doc_id": doc_id}, ensure_ascii=False) + "\n")
            abs_list = d.get("abstract", []) or []
            if isinstance(abs_list, str): abs_list = [abs_list]
            f_docs.write(json.dumps({"doc_id": doc_id, "title": str(d.get("title", "") or ""),
                                     "sentences": [str(s) for s in abs_list]}, ensure_ascii=False) + "\n")

    # Build rankings ONLY for the 90 dev claims. The 210 holdout IDs are reserved for LR3 and are not queried here.
    all_dev_file_claims = read_jsonl("data/claims_dev.jsonl")
    split = json.loads(Path("data/splits.json").read_text(encoding="utf-8"))
    dev_ids = {str(x) for x in split["dev_ids"]}
    claims = [c for c in all_dev_file_claims if str(c["id"]) in dev_ids]
    if len(claims) != 90:
        raise ValueError(f"Expected only 90 dev claims for retrieval index; found {len(claims)}")
    q_instruction = str(config["retrieval"].get("query_instruction", ""))
    queries = [q_instruction + str(c["claim"]) for c in claims]
    q_start = time.perf_counter()
    q_vectors = model.encode(queries, batch_size=int(config["retrieval"].get("batch_size", 64)),
                             show_progress_bar=True, convert_to_numpy=True,
                             normalize_embeddings=bool(config["retrieval"].get("normalize_embeddings", True)),
                             device="cpu").astype(np.float32)
    query_encode_s = time.perf_counter() - q_start
    map_ids = [str(d["doc_id"]) for d in docs]
    rankings_path = out / "rankings.jsonl"
    total_rank_s = 0.0
    with open(rankings_path, "w", encoding="utf-8") as f:
        for claim, qv in zip(claims, q_vectors):
            t0 = time.perf_counter()
            scores = embeddings @ qv
            order = np.argsort(-scores, kind="stable")[:int(config["retrieval"].get("top_k_saved", 5))]
            rank_s = time.perf_counter() - t0
            total_rank_s += rank_s
            row = {"claim_id": str(claim["id"]), "claim": claim["claim"],
                   "found": [{"rank": j + 1, "doc_id": map_ids[int(ix)], "score": float(scores[ix])}
                             for j, ix in enumerate(order)],
                   "query_encode_seconds_amortized": query_encode_s / max(1, len(claims)),
                   "ranking_seconds": rank_s,
                   "search_time_seconds_estimated": query_encode_s / max(1, len(claims)) + rank_s}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    doc_map_hash = sha256_file(out / "doc_map.jsonl")
    actual_revision = None
    try:
        actual_revision = getattr(model[0].auto_model.config, "_commit_hash", None)
    except Exception:
        actual_revision = None
    passport = {
        "encoder_model": model_name, "requested_revision": revision, "resolved_revision": actual_revision,
        "sentence_transformers_version": __import__("importlib.metadata", fromlist=["version"]).version("sentence-transformers"),
        "device": "cpu", "dimension": int(embeddings.shape[1]),
        "max_sequence_length": max_len, "normalization": bool(config["retrieval"].get("normalize_embeddings", True)),
        "query_prefix": q_instruction, "document_prefix": "none",
        "document_text_format": "title + newline + abstract sentences joined by one space",
        "documents": len(docs), "truncated_documents": int(truncated),
        "truncated_fraction": float(truncated / len(docs)),
        "raw_token_length_min": int(min(raw_lens)), "raw_token_length_median": float(np.median(raw_lens)),
        "raw_token_length_max": int(max(raw_lens)),
        "embedding_shape": list(embeddings.shape), "embedding_dtype": str(embeddings.dtype),
        "vectors_file": str(vectors_path), "vectors_sha256": vec_hash,
        "doc_map_sha256": doc_map_hash, "rankings_claim_count": len(claims),
        "corpus_embedding_seconds": encode_seconds, "query_embedding_total_seconds": query_encode_s,
        "ranking_total_seconds": total_rank_s,
    }
    index_manifest = {"vectors_sha256": vec_hash, "doc_map_sha256": doc_map_hash,
                      "documents_sha256": sha256_file(out / "documents.jsonl"),
                      "rankings_sha256": sha256_file(rankings_path)}
    write_json(passport, out / "passport.json")
    write_json(index_manifest, out / "manifest.json")
    # The course asks for one data manifest that also records the index passport.
    data_manifest_path = Path("data/manifest.json")
    if data_manifest_path.exists():
        data_manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
        data_manifest["index_passport"] = passport
        data_manifest["index_files"] = index_manifest
        write_json(data_manifest, data_manifest_path)
    print(json.dumps(passport, indent=2, ensure_ascii=False))
    return passport


def load_index():
    base = Path("index")
    for name in ("vectors.npy", "doc_map.jsonl", "documents.jsonl", "rankings.jsonl", "passport.json"):
        if not (base / name).exists():
            raise FileNotFoundError(f"index/{name} is missing; run python build_index.py")
    vectors = np.load(base / "vectors.npy", mmap_mode="r")
    doc_map = read_jsonl(base / "doc_map.jsonl")
    documents = {str(d["doc_id"]): d for d in read_jsonl(base / "documents.jsonl")}
    rankings = {str(r["claim_id"]): r for r in read_jsonl(base / "rankings.jsonl")}
    if len(doc_map) != vectors.shape[0] or len(documents) != vectors.shape[0]:
        raise ValueError("Index matrix/document mapping size mismatch")
    passport = json.loads((base / "passport.json").read_text(encoding="utf-8"))
    if sha256_file(base / "vectors.npy") != passport.get("vectors_sha256"):
        raise ValueError("Embedding matrix SHA-256 mismatch; rebuild the index")
    if sha256_file(base / "doc_map.jsonl") != passport.get("doc_map_sha256"):
        raise ValueError("Row-to-doc_id mapping SHA-256 mismatch; rebuild the index")
    index_manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    for filename, hash_key in (("documents.jsonl", "documents_sha256"), ("rankings.jsonl", "rankings_sha256")):
        if sha256_file(base / filename) != index_manifest.get(hash_key):
            raise ValueError(f"Index file hash mismatch for {filename}; rebuild the index")
    if len(rankings) != 90:
        raise ValueError(f"Expected rankings for 90 dev claims only (holdout is reserved for LR3), got {len(rankings)}")
    return vectors, doc_map, documents, rankings
