import json
from pathlib import Path
from src.lr2.utils import read_jsonl, sha256_file
from src.lr2.index import load_index


def main():
    required=["data/manifest.json","data/splits.json","data/claims_dev_labeled.jsonl","index/passport.json"]
    missing=[p for p in required if not Path(p).exists()]
    if missing: raise SystemExit("Missing artifacts: "+", ".join(missing))
    manifest=json.loads(Path("data/manifest.json").read_text(encoding="utf-8"))
    split=json.loads(Path("data/splits.json").read_text(encoding="utf-8"))
    claims=read_jsonl("data/claims_dev_labeled.jsonl")
    vectors,doc_map,docs,rankings=load_index()
    assert len(split["dev_ids"])==90 and len(split["holdout_ids"])==210
    assert len(vectors)==5183 and len(doc_map)==5183
    assert len(rankings)==90
    assert manifest["archive_sha256"]
    print({"manifest": "OK", "dev":len(split["dev_ids"]),"holdout_reserved":len(split["holdout_ids"]),
           "index_shape":list(vectors.shape),"ranking_claims":len(rankings),
           "vectors_sha256":sha256_file("index/vectors.npy")})

if __name__=="__main__": main()
