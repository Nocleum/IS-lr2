from __future__ import annotations
import hashlib, json, tarfile
from pathlib import Path, PurePosixPath
import requests
from .utils import sha256_file, write_json, read_jsonl

REQUIRED_FILES = ("corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl")
EXPECTED_ARCHIVE_SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"


def claim_label(claim):
    evidence = claim.get("evidence") or {}
    labels = {item["label"] for entries in evidence.values() for item in entries if item.get("label")}
    if not evidence:
        return "NOINFO"
    return next(iter(labels)) if len(labels) == 1 else None


def rationale_sentences(item):
    # SciFact releases use `sentences`; the handout calls the same indices `rationale`.
    raw = item.get("rationale") or item.get("sentences") or []
    return [int(x) for x in raw]


def split_dev(claims, per_class=30):
    by_class = {}
    excluded = []
    for c in claims:
        label = claim_label(c)
        if label is None:
            excluded.append({"id": c.get("id"), "reason": "mixed evidence labels"})
            continue
        by_class.setdefault(label, []).append(c["id"])
    dev, holdout = [], []
    for label in ("SUPPORT", "CONTRADICT", "NOINFO"):
        ids = sorted(by_class.get(label, []), key=lambda i: hashlib.sha256(f"scifact:{i}".encode()).hexdigest())
        dev += ids[:per_class]
        holdout += ids[per_class:]
    return dev, holdout, excluded, {k: len(v) for k, v in by_class.items()}


def _find_members(tf):
    found = {}
    for m in tf.getmembers():
        if not m.isfile():
            continue
        base = PurePosixPath(m.name).name
        if base.startswith("._") or base == ".DS_Store":
            continue
        if base in REQUIRED_FILES:
            found[base] = m
    return found


def prepare_data(config, force=False, allow_hash_mismatch=False):
    data_dir = Path("data")
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_path = raw_dir / "scifact_data.tar.gz"
    url = config["data"]["archive_url"]
    expected = config["data"].get("archive_sha256", EXPECTED_ARCHIVE_SHA256)
    if force or not archive_path.exists():
        response = requests.get(url, timeout=120, stream=True)
        response.raise_for_status()
        with open(archive_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk: f.write(chunk)
    archive_sha = sha256_file(archive_path)
    if expected and archive_sha.lower() != expected.lower() and not allow_hash_mismatch:
        raise ValueError(
            f"SciFact archive SHA-256 mismatch: expected {expected}, got {archive_sha}. "
            "The course handout pins the archive checksum; inspect the downloaded release before using --allow-hash-mismatch."
        )

    extracted = {}
    with tarfile.open(archive_path, "r:gz") as tf:
        members = _find_members(tf)
        missing = set(REQUIRED_FILES) - set(members)
        if missing: raise FileNotFoundError(f"SciFact archive misses: {sorted(missing)}")
        for name, member in members.items():
            src = tf.extractfile(member)
            if src is None: raise RuntimeError(f"Cannot read archive member {member.name}")
            target = data_dir / name
            target.write_bytes(src.read())
            extracted[name] = {"archive_member": member.name, "bytes": target.stat().st_size, "sha256": sha256_file(target)}

    corpus = read_jsonl(data_dir / "corpus.jsonl")
    dev_claims = read_jsonl(data_dir / "claims_dev.jsonl")
    train_claims = read_jsonl(data_dir / "claims_train.jsonl")
    if not corpus or not dev_claims:
        raise ValueError("SciFact corpus or claims_dev is empty")
    doc_ids = [str(d["doc_id"]) for d in corpus]
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("Duplicate doc_id values in SciFact corpus")
    if len(corpus) != int(config["data"].get("expected_corpus_records", 5183)):
        raise ValueError(f"Expected 5183 corpus annotations; found {len(corpus)}")
    if len(dev_claims) != int(config["data"].get("expected_claims_dev_records", 300)):
        raise ValueError(f"Expected 300 claims_dev rows; found {len(dev_claims)}")
    claim_ids = [str(c["id"]) for c in dev_claims]
    if len(claim_ids) != len(set(claim_ids)):
        raise ValueError("Duplicate claim id values in claims_dev")

    dev_ids, holdout_ids, excluded, class_counts = split_dev(dev_claims, int(config["data"].get("dev_per_class", 30)))
    by_id = {str(c["id"]): c for c in dev_claims}
    labels_dev = [claim_label(by_id[str(i)]) for i in dev_ids]
    labels_hold = [claim_label(by_id[str(i)]) for i in holdout_ids]
    dev_dist = {lab: labels_dev.count(lab) for lab in ("SUPPORT", "CONTRADICT", "NOINFO")}
    hold_dist = {lab: labels_hold.count(lab) for lab in ("SUPPORT", "CONTRADICT", "NOINFO")}
    if len(dev_ids) != 90 or dev_dist != {"SUPPORT": 30, "CONTRADICT": 30, "NOINFO": 30}:
        raise ValueError(f"Unexpected dev split: n={len(dev_ids)}, class counts={dev_dist}")
    expected_hold = {"SUPPORT": 94, "CONTRADICT": 34, "NOINFO": 82}
    if len(holdout_ids) != 210 or hold_dist != expected_hold:
        raise ValueError(f"Unexpected holdout split: n={len(holdout_ids)}, class counts={hold_dist}")

    # Persist labels in a separate evaluation-only file. Retrieval/model modules do not import it.
    with open(data_dir / "claims_dev_labeled.jsonl", "w", encoding="utf-8") as f:
        for c in dev_claims:
            row = dict(c); row["gold_label"] = claim_label(c)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json({
        "split_rule": "Per class, sort IDs by SHA256('scifact:<id>') and take first 30 for dev; remainder held out for LR3.",
        "class_order": ["SUPPORT", "CONTRADICT", "NOINFO"],
        "dev_ids": dev_ids, "holdout_ids": holdout_ids,
        "dev_counts": dev_dist, "holdout_counts": hold_dist,
        "excluded_claims": excluded,
    }, data_dir / "splits.json")

    # Recalculate output file hashes after generating the labelled/split files.
    output_hashes = {}
    for name in (*REQUIRED_FILES, "claims_dev_labeled.jsonl", "splits.json"):
        p = data_dir / name
        output_hashes[name] = {"bytes": p.stat().st_size, "records": len(read_jsonl(p)) if p.suffix == ".jsonl" else None,
                               "sha256": sha256_file(p)}
    manifest = {
        "dataset": "SciFact official release",
        "source_url": url,
        "archive_sha256": archive_sha,
        "archive_expected_sha256_from_course_handout": expected,
        "archive_hash_matches_course_handout": archive_sha.lower() == expected.lower(),
        "archive_source_note": "The course handout gives the SHA-256 pinned on 2026-09-25.",
        "corpus_records": len(corpus), "claims_dev_records": len(dev_claims), "claims_train_records": len(train_claims),
        "class_counts_before_split": class_counts,
        "dev_records": len(dev_ids), "holdout_records": len(holdout_ids),
        "dev_ids": dev_ids, "holdout_ids": holdout_ids,
        "dev_class_counts": dev_dist, "holdout_class_counts": hold_dist,
        "excluded_mixed_label_claims": excluded,
        "extracted_archive_files": extracted,
        "output_files": output_hashes,
        "holdout_policy": "Holdout is reserved for LR3 and is not used in LR2 experiments.",
    }
    write_json(manifest, data_dir / "manifest.json")
    print(json.dumps({"corpus": len(corpus), "claims_dev": len(dev_claims), "dev": dev_dist,
                      "holdout": hold_dist, "excluded": len(excluded), "archive_sha256": archive_sha}, indent=2))
    return manifest
