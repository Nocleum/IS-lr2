from pathlib import Path
import os
import yaml


def load_config(path="configs/lr2.yaml"):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Config must be a YAML mapping")
    for key in ("retrieval", "llm", "data", "runs"):
        if key not in cfg:
            raise ValueError(f"Missing config section: {key}")
    return cfg


def load_endpoint(path="endpoint.yaml"):
    ep = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if ep.get("api_key_env"):
        variable = ep["api_key_env"]
        if not os.getenv(variable):
            raise ValueError(f"Environment variable {variable} is required by endpoint.yaml")
        ep["api_key"] = os.environ[variable]
    if not ep.get("base_url") or not ep.get("model"):
        raise ValueError("endpoint.yaml must define base_url and model")
    return ep
