"""Turn run records into tables. No number in the paper is typed by hand (Stage 5.4).

Outputs (tables/):
  runs.csv              one row per run
  tuning.csv            dev accuracy per LR, chosen LR, grid-edge flag
  main_summary.csv      mean / std / n of test metrics per task x method (main family)
  profile_summary.csv   median over repeats per method x batch x length
  inference.csv         latency, merge check, checkpoint size
  pilot_report.md       Phase 0 gate checks + GPU-hour re-estimate (when pilot runs exist)

Example:
  python src/collect.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import PROFILES_DIR, RESULTS_DIR, ROOT, load_config

TABLES = ROOT / "tables"


def load_runs() -> pd.DataFrame:
    rows = []
    for p in sorted(RESULTS_DIR.glob("*.json")):
        if p.name in ("length_coverage.json",):
            continue
        r = json.loads(p.read_text())
        if "config" not in r:
            continue
        c, prm = r["config"], r.get("params", {})
        rows.append({
            "name": r["name"], "status": r["status"], "family": c["family"], "task": c["task"],
            "method": c["method"], "base_method": c["base_method"], "seed": c["seed"], "lr": c["lr"],
            "r": c.get("r"), "alpha": c.get("alpha"), "targets": c.get("targets"),
            "train_size": c.get("train_size") or r.get("data", {}).get("n_train"),
            "dev_best": r.get("best", {}).get("dev_acc"), "best_step": r.get("best", {}).get("step"),
            "test_acc": r.get("test", {}).get("acc"), "test_f1": r.get("test", {}).get("f1_pos"),
            "test_f1_macro": r.get("test", {}).get("f1_macro"),
            "params_trainable": prm.get("params_trainable"),
            "params_excl_head": prm.get("params_trainable_excl_head"),
            "trainable_pct": prm.get("trainable_pct"),
            "steps": r.get("steps_total"), "train_time_s": r.get("train_time_s"), "tokens": r.get("tokens"),
            "wall_time_s": r.get("wall_time_s"), "peak_mem_gb": r.get("peak_mem_alloc_gb"),
            "nonfinite_losses": r.get("nonfinite_losses"), "gpu": r.get("env", {}).get("gpu_name", "cpu"),
            "debug_tiny": c.get("debug_tiny"),
        })
    return pd.DataFrame(rows)


def tuning_table(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per task x method over the tuning families that decide its LR (configs `lr_selection`):
    dev accuracy at every LR tried, the chosen LR, and whether it sits on the edge of what was tried."""
    import sweep
    recs = sweep.tuning_runs(cfg=cfg)
    if not recs:
        return pd.DataFrame()
    chosen = sweep.tuned_lrs(cfg=cfg)
    rows = {}
    for r in recs:
        c = r["config"]
        rows.setdefault((c["task"], c["base_method"]), []).append((c["lr"], r["best"]["dev_acc"], c["family"]))
    out = []
    for (task, m), v in sorted(rows.items()):
        v.sort()
        lrs = [x[0] for x in v]
        lr = chosen[(task, m)]
        out.append({"task": task, "method": m,
                    "dev_by_lr": "  ".join(f"{a:g}:{d:.3f}" for a, d, _ in v),
                    "families": ",".join(sorted({f for *_, f in v})),
                    "chosen_lr": lr, "chosen_dev": round(max(d for a, d, _ in v if a == lr), 4),
                    "on_grid_edge": lr in (min(lrs), max(lrs)), "n_lrs": len(lrs)})
    return pd.DataFrame(out)


def main_summary(df: pd.DataFrame) -> pd.DataFrame:
    m = df[(df.family == "main") & (df.status == "done")]
    if m.empty:
        return m
    agg = m.groupby(["task", "method"]).agg(
        n=("test_acc", "size"), test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"),
        test_f1_mean=("test_f1", "mean"), test_f1_std=("test_f1", "std"),
        dev_mean=("dev_best", "mean"), peak_mem_gb=("peak_mem_gb", "median"),
        train_time_s=("train_time_s", "median"), params_trainable=("params_trainable", "first"),
        trainable_pct=("trainable_pct", "first"),
    ).reset_index()
    for c in ("test_acc_mean", "test_acc_std", "test_f1_mean", "test_f1_std", "dev_mean"):
        agg[c] = 100 * agg[c]
    return agg.round(3)


def profile_tables():
    tr, inf = [], []
    for p in sorted(PROFILES_DIR.glob("*.json")):
        r = json.loads(p.read_text())
        if r.get("kind") == "train":
            parts = (r.get("memory_gb") or {}).get("parts_gb") or {}
            tr.append({"method": r["method"], "batch": r["batch_size"], "seq_len": r["seq_len"],
                       "repeat": r["repeat"], "status": r["status"], "gpu": r["env"].get("gpu_name", "cpu"),
                       "peak_alloc_gb": r.get("peak_alloc_gb"),
                       "step_s": (r.get("step_time_s") or {}).get("median"),
                       "fwd_s": (r.get("fwd_s") or {}).get("median"),
                       "bwd_s": (r.get("bwd_s") or {}).get("median"),
                       "opt_s": (r.get("opt_s") or {}).get("median"),
                       "throughput": r.get("throughput_samples_s"), "energy_j": r.get("energy_j"),
                       **{f"mem_{k}": v for k, v in parts.items()}})
        elif r.get("kind") == "inference":
            row = {"method": r["method"], "gpu": r["env"].get("gpu_name", "cpu"),
                   "checkpoint_mib": r["checkpoint_bytes"] / 2**20,
                   "merge_max_abs_logit_diff": r.get("merge_max_abs_logit_diff")}
            row.update({f"lat_{k}_ms": v["median_ms"] for k, v in r["latency"].items()})
            inf.append(row)
    trd = pd.DataFrame(tr)
    if not trd.empty:
        done = trd[trd.status == "done"]
        num = [c for c in done.columns if c not in ("method", "batch", "seq_len", "repeat", "status", "gpu")]
        summ = done.groupby(["gpu", "method", "batch", "seq_len"])[num].median().reset_index()
        ooms = trd[trd.status == "oom"][["gpu", "method", "batch", "seq_len"]].drop_duplicates().assign(oom=True)
        trd = summ.merge(ooms, how="outer", on=["gpu", "method", "batch", "seq_len"])
    return trd, pd.DataFrame(inf)


def pilot_report(df: pd.DataFrame, cfg: dict) -> str | None:
    p = df[df.family == "pilot"]
    if p.empty:
        return None
    lines = ["# Phase 0 pilot report", ""]
    for _, r in p.iterrows():
        rec = json.loads((RESULTS_DIR / f"{r['name']}.json").read_text())
        labels = np.load(ROOT / rec["preds_file"])["labels"] if r.status == "done" else None
        majority = float(max(np.mean(labels), 1 - np.mean(labels))) if labels is not None else None
        sps = r.train_time_s / r.steps if r.status == "done" else None
        lines.append(
            f"- **{r.method}** — status {r.status}; dev {fmt(r.dev_best)}, test {fmt(r.test_acc)} "
            f"(majority baseline {fmt(majority)}); peak {fmt(r.peak_mem_gb, 2)} GB; "
            f"{fmt(sps, 3)} s/step; non-finite losses {ifmt(r.nonfinite_losses)}; "
            f"best at step {ifmt(r.best_step)}/{ifmt(r.steps)}")
    lines += ["", "## Gate checklist", "",
              "- [ ] All five methods finished with status done",
              "- [ ] FT and both LoRA runs clearly above the majority baseline on dev and test",
              "- [ ] No non-finite losses (else check fp16 / LR)",
              "- [ ] Best step not always the last step (else the epoch budget may be too short)",
              "- [ ] Profiling smoke run: memory parts sum to roughly the peak; step times recorded",
              "- [ ] `length_coverage.json`: every task covers >= 99% of examples at its max_len",
              ""]
    lines += budget_estimate(p, cfg)
    return "\n".join(lines)


def budget_estimate(p: pd.DataFrame, cfg: dict) -> list[str]:
    """Re-estimate GPU-hours from measured RTE tokens/s and planned token counts (Phase 0 gate)."""
    cov_path = RESULTS_DIR / "length_coverage.json"
    done = p[p.status == "done"]
    if done.empty or not cov_path.exists():
        return ["Budget re-estimate: needs finished pilot runs and results/length_coverage.json "
                "(run `python src/pilot_checks.py`)."]
    cov = {c["task"]: c for c in json.loads(cov_path.read_text())}
    tok_s = {r.method: r.tokens / r.train_time_s for _, r in done.iterrows()}
    import sweep
    total_h = 0.0
    rows = ["## GPU-hour re-estimate (from measured RTE tokens/s; rough)", "",
            "| Family | Runs | Est. GPU-hours |", "| --- | --- | --- |"]
    for fam in ("tune", "main", "a1_rank", "a2_modules", "a3_datasize"):
        runs = sweep.expand(cfg, [fam])
        h = 0.0
        for r in runs:
            t = cfg["tasks"][r["task"]]
            n_train = (r.get("train_size") or cov[r["task"]]["n_train"])
            epochs = r.get("epochs") or t["epochs"]
            toks = n_train * epochs * cov[r["task"]]["mean_len"]
            speed = tok_s.get(r["base_method"]) or np.median(list(tok_s.values()))
            h += toks / speed / 3600 * 1.08          # + ~8% for dense dev evaluation
        total_h += h
        rows.append(f"| {fam} | {len(runs)} | {h:.1f} |")
    rows.append(f"| **total** | | **{total_h:.1f}** |")
    rows += ["", "Assumes tokens/s on other tasks equals RTE's; dynamic padding makes this approximate."]
    return rows


def ifmt(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else str(int(x))


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    cfg = load_config()
    TABLES.mkdir(exist_ok=True)
    df = load_runs()
    if df.empty:
        print("no run records yet")
    else:
        df.to_csv(TABLES / "runs.csv", index=False)
        print(f"runs.csv: {len(df)} runs ({(df.status == 'done').sum()} done)")
        tt = tuning_table(df, cfg)
        if not tt.empty:
            tt.to_csv(TABLES / "tuning.csv", index=False)
            print("\nTuning:\n", tt.to_string(index=False))
        ms = main_summary(df)
        if not ms.empty:
            ms.to_csv(TABLES / "main_summary.csv", index=False)
            print("\nMain:\n", ms.to_string(index=False))
        rep = pilot_report(df, cfg)
        if rep:
            (TABLES / "pilot_report.md").write_text(rep)
            print("\n" + rep)
    trd, inf = profile_tables()
    if not trd.empty:
        trd.to_csv(TABLES / "profile_summary.csv", index=False)
        print("\nProfiling:\n", trd.round(4).to_string(index=False))
    if not inf.empty:
        inf.to_csv(TABLES / "inference.csv", index=False)
        print("\nInference:\n", inf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
