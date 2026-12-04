import argparse
from src.lr2.config import load_config
from src.lr2.index import build_index

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build the SciFact dense embedding index on CPU")
    p.add_argument("--config", default="configs/lr2.yaml")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    build_index(load_config(a.config), force=a.force)
