"""Expand run families from configs/experiments.yaml into runs, and execute them.

- Each run is a separate subprocess (clean GPU memory between runs).
- Finished runs are skipped (results/*.json with status "done"), so a killed Kaggle
  session just resumes where it stopped.
- lr: auto = best dev accuracy of the `tune` family (seed 0) for that task and base method.
- Two GPUs: start two processes, one per GPU, each taking every other run:
    CUDA_VISIBLE_DEVICES=0 python src/sweep.py --families tune --shard 0 --nshards 2 &
    CUDA_VISIBLE_DEVICES=1 python src/sweep.py --families tune --shard 1 --nshards 2 &

Example:
  python src/sweep.py --families pilot --dry_run
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from common import RESULTS_DIR, ROOT, load_config

TRAIN = ROOT / "src" / "train.py"


def tuned_lrs(results_dir: Path = RESULTS_DIR, cfg: dict | None = None) -> dict:
    """{(task, base_method): best_lr} from finished seed-0 tuning runs of the families that
    configs/experiments.yaml `lr_selection` names for each task. Ties -> smaller LR."""
    cfg = cfg or load_config()
    best = {}
    for task, fams in cfg.get("lr_selection", {}).items():
        for fam in fams:
            for p in results_dir.glob(f"{fam}_{task}_*.json"):
                r = json.loads(p.read_text())
                c = r.get("config", {})
                if r.get("status") != "done" or c.get("family") != fam or c.get("seed") != 0:
                    continue
                key = (c["task"], c["base_method"])
                cand = (r["best"]["dev_acc"], -c["lr"])
                if key not in best or cand > best[key][0]:
                    best[key] = (cand, c["lr"])
    return {k: v[1] for k, v in best.items()}


def tuning_runs(results_dir: Path = RESULTS_DIR, cfg: dict | None = None) -> list[dict]:
    """All finished tuning records that count towards LR selection."""
    cfg = cfg or load_config()
    out = []
    for task, fams in cfg.get("lr_selection", {}).items():
        for fam in fams:
            for p in results_dir.glob(f"{fam}_{task}_*.json"):
                r = json.loads(p.read_text())
                if r.get("status") == "done" and r["config"].get("family") == fam:
                    out.append(r)
    return out


def expand(cfg: dict, families: list[str], only_tasks=None, only_methods=None) -> list[dict]:
    runs, lrs = [], tuned_lrs(cfg=cfg)
    for fam in families:
        f = cfg["families"][fam]
        for task in f["tasks"]:
            if only_tasks and task not in only_tasks:
                continue
            tcfg = cfg["tasks"][task]
            seeds = tcfg["seeds"] if f["seeds"] == "task_default" else f["seeds"]
            for method in f["methods"]:
                if only_methods and method not in only_methods:
                    continue
                for v in _variants(f, method):
                    base = {"family": fam, "task": task, "base_method": method, **v}
                    base.setdefault("method", method)
                    if fam == "tune" and tcfg.get("tune_epochs"):
                        base["epochs"] = tcfg["tune_epochs"]
                    if isinstance(f.get("epochs"), dict) and task in f["epochs"]:
                        base["epochs"] = f["epochs"][task]
                    if method in f.get("save_ckpt_for", []):
                        base["save_ckpt"] = True
                    if method in f.get("save_adapter_for", []) or f.get("save_adapter"):
                        base["save_adapter"] = True
                    if f.get("min_steps"):
                        base["min_steps"] = f["min_steps"]
                    for lr in _lrs(f, cfg, task, method, lrs):
                        for seed in seeds:
                            runs.append({**base, "lr": lr, "seed": seed})
    return runs


def _variants(f: dict, method: str) -> list[dict]:
    if "sweep" in f and "r" in f["sweep"]:
        return [{"r": r, "method": f"{method}_r{r}"} for r in f["sweep"]["r"]]
    if "sweep" in f and "train_size" in f["sweep"]:
        return [{"train_size": n, "method": f"{method}_n{n}"} for n in f["sweep"]["train_size"]]
    if "variants" in f:
        out = []
        for v in f["variants"]:
            label = f"lora_{v.get('targets', 'qv')}_r{v['r']}"
            if v.get("rslora"):
                label += "_rs"
            if "alpha" in v and not v.get("rslora"):
                label += f"_a{v['alpha']:g}"
            out.append({**v, "method": label})
        return out
    return [{}]


def _lrs(f, cfg, task, method, tuned) -> list:
    spec = f["lr"]
    if spec == "grid":
        return cfg["methods"][method]["lr_grid"]
    if spec == "auto":
        return [tuned.get((task, method))]          # None -> not yet tunable, skipped at run time
    if isinstance(spec, dict) and "per_task" in spec:
        return list(spec["per_task"].get(task, {}).get(method, []))
    if isinstance(spec, dict):
        return [spec[method]]
    return [float(spec)]


def to_argv(run: dict, extra: list[str]) -> list[str]:
    argv = [sys.executable, str(TRAIN)]
    for k in ("family", "task", "method", "base_method", "seed", "lr", "targets", "r", "alpha",
              "train_size", "epochs", "min_steps"):
        if run.get(k) is not None:
            argv += [f"--{k}", str(run[k])]
    for flag in ("rslora", "save_ckpt", "save_adapter"):
        if run.get(flag):
            argv.append(f"--{flag}")
    return argv + extra


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--methods", nargs="+")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--debug_tiny", action="store_true")
    ap.add_argument("--max_steps", type=int)
    ap.add_argument("--epochs", type=float, help="override epochs for every run (smoke tests only)")
    a = ap.parse_args(argv)

    cfg = load_config()
    runs = expand(cfg, a.families, a.tasks, a.methods)
    runs = [r for i, r in enumerate(runs) if i % a.nshards == a.shard]
    extra = (["--debug_tiny"] if a.debug_tiny else []) + (["--max_steps", str(a.max_steps)] if a.max_steps else [])
    if a.epochs is not None:
        for r in runs:
            r["epochs"] = a.epochs
    print(f"{len(runs)} runs in shard {a.shard}/{a.nshards}")
    for i, r in enumerate(runs):
        if r["lr"] is None:
            print(f"[{i+1}/{len(runs)}] skip (no tuned LR yet): {r['family']} {r['task']} {r['method']} s{r['seed']}")
            continue
        cmd = to_argv(r, extra)
        print(f"[{i+1}/{len(runs)}] {' '.join(cmd[2:])}", flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
