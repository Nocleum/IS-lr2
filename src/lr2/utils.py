from __future__ import annotations
import hashlib, json, os, random, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def write_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def append_jsonl(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL {path}:{line_no}: {exc}") from exc
    return rows


def git_metadata(require_clean=False):
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip()
        return {"commit": commit, "dirty": bool(dirty)}
    except (FileNotFoundError, subprocess.CalledProcessError):
        if require_clean:
            raise RuntimeError("Run git init/add/commit before an official experiment.")
        return {"commit": None, "dirty": None}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def package_versions():
    from importlib.metadata import PackageNotFoundError, version
    names = ["numpy", "pandas", "sentence-transformers", "transformers", "torch", "openai", "mlflow", "vllm"]
    out = {"python": sys.version.split()[0]}
    for name in names:
        try: out[name] = version(name)
        except PackageNotFoundError: out[name] = None
    return out
