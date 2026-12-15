"""Shared helpers: config loading, run identity, environment capture, run records, seeding."""
from __future__ import annotations

import os

# Must be set before CUDA/cuBLAS is first initialised (environment() touches CUDA early),
# otherwise cuBLAS matmuls are not reproducible run to run (seen in pilot run 2).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
PREDS_DIR = ROOT / "preds"
CKPT_DIR = ROOT / "ckpts"
SPLITS_DIR = ROOT / "splits"
PROFILES_DIR = ROOT / "profiles"

# Keys that define a run's identity. Anything not listed here (e.g. output paths)
# does not change the hash, so a re-launched run is recognised as already done.
IDENTITY_KEYS = (
    "family", "task", "method", "seed", "lr", "model", "targets", "r", "alpha",
    "lora_dropout", "rslora", "train_size", "epochs", "min_steps", "max_steps",
    "batch_size", "max_len", "debug_tiny",
)


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "experiments.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def run_id(cfg: dict) -> str:
    ident = {k: cfg.get(k) for k in IDENTITY_KEYS}
    blob = json.dumps(ident, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def run_name(cfg: dict) -> str:
    """Human-readable file stem, e.g. main_rte_lora_qv_s0_<hash>."""
    return f"{cfg['family']}_{cfg['task']}_{cfg['method']}_s{cfg['seed']}_{run_id(cfg)}"


def result_path(cfg: dict) -> Path:
    return RESULTS_DIR / f"{run_name(cfg)}.json"


def is_done(cfg: dict) -> bool:
    p = result_path(cfg)
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text()).get("status") == "done"
    except json.JSONDecodeError:
        return False


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default))
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def environment() -> dict:
    """Everything needed to say where a number came from (Stage 5.4)."""
    import datasets
    import peft
    import transformers

    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "datasets": datasets.__version__,
        "cuda_available": torch.cuda.is_available(),
        "hostname": platform.node(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        env.update(
            gpu_name=torch.cuda.get_device_name(idx),
            gpu_count=torch.cuda.device_count(),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            gpu_mem_total_gb=round(torch.cuda.get_device_properties(idx).total_memory / 2**30, 2),
        )
        try:
            import subprocess
            env["driver"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip().splitlines()[0]
        except Exception:
            env["driver"] = None
    return env


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Call BEFORE building the model so the classifier head init is identical across
    methods for a given seed (this is what makes the design paired, Stage 4.3)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # warn_only: ops without a deterministic kernel warn instead of failing the run
        torch.use_deterministic_algorithms(True, warn_only=True)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
