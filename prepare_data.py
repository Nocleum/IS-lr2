import argparse
from src.lr2.config import load_config
from src.lr2.data import prepare_data

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Download and prepare the official SciFact release")
    p.add_argument("--config", default="configs/lr2.yaml")
    p.add_argument("--force", action="store_true", help="Download archive again")
    p.add_argument("--allow-hash-mismatch", action="store_true", help="Explicitly override the course-pinned archive checksum")
    a = p.parse_args()
    prepare_data(load_config(a.config), force=a.force, allow_hash_mismatch=a.allow_hash_mismatch)
