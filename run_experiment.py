import argparse
from src.lr2.runner import run_experiment

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run one LR2 evaluation series")
    p.add_argument("--experiment", required=True, choices=["exp1", "exp2"])
    p.add_argument("--config", default="configs/lr2.yaml")
    p.add_argument("--endpoint", default="endpoint.yaml")
    p.add_argument("--resume", default=None, help="Resume an existing runs/<run_id> directory")
    p.add_argument("--allow-dirty", action="store_true", help="Debug only; do not include such runs in final results")
    a = p.parse_args()
    run_experiment(a.experiment, a.config, a.endpoint, a.resume, a.allow_dirty)
