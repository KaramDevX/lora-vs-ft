"""All numbers and figures for the paper (reduced study), from results/, preds/, profiles/.

Main view: for each task x method, seed 0 = the `tune` run at the chosen LR (identical config), seeds 1-2 =
`main_fast`. Writes tables/summary.json, tables/*.csv and figures/*.png.

Example:
  python src/analyze.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import sweep
from common import PROFILES_DIR, RESULTS_DIR, ROOT, load_config

TABLES, FIGS = ROOT / "tables", ROOT / "figures"
METHODS = ["ft", "lora_qv", "lora_all", "bitfit", "head_only"]
LABEL = {"ft": "Full FT", "lora_qv": "LoRA-qv", "lora_all": "LoRA-all", "bitfit": "BitFit", "head_only": "Head-only"}
COLOR = {"ft": "#191919", "lora_qv": "#257de0", "lora_all": "#f47230", "bitfit": "#00b894", "head_only": "#9c9c9c"}
TASKS = ["sst2", "mrpc", "rte"]
TNAME = {"sst2": "SST-2", "mrpc": "MRPC", "rte": "RTE"}
DELTA = {"sst2": 1.0, "mrpc": 1.0, "rte": 2.0}


def load(results=RESULTS_DIR):
    recs = []
    for p in results.glob("*.json"):
        r = json.loads(p.read_text())
        if isinstance(r, dict) and "config" in r and r.get("status") == "done" and not r["config"].get("debug_tiny"):
            recs.append(r)
    return recs


def main_view(recs, cfg):
    lrs = sweep.tuned_lrs(cfg=cfg)
    view = defaultdict(dict)       # (task, method) -> seed -> record
    for r in recs:
        c = r["config"]
        if c["base_method"] != c["method"] or c.get("train_size"):
            continue
        if c["family"] == "tune" and c["seed"] == 0 and lrs.get((c["task"], c["method"])) == c["lr"]:
            view[(c["task"], c["method"])][0] = r
        elif c["family"] == "main_fast" and lrs.get((c["task"], c["method"])) == c["lr"]:
            view[(c["task"], c["method"])][c["seed"]] = r
    return view


def preds(r):
    z = np.load(ROOT / r["preds_file"])
    return z["logits"].argmax(-1), z["labels"]


def accuracy_table(view):
    rows = []
    for t in TASKS:
        for m in METHODS:
            runs = view.get((t, m), {})
            if not runs:
                continue
            acc = np.array([100 * runs[s]["test"]["acc"] for s in sorted(runs)])
            f1 = np.array([100 * runs[s]["test"]["f1_pos"] for s in sorted(runs)])
            r0 = next(iter(runs.values()))
            rows.append({"task": t, "method": m, "n": len(acc), "seeds": sorted(runs),
                         "acc_mean": acc.mean(), "acc_std": acc.std(ddof=1) if len(acc) > 1 else np.nan,
                         "acc_by_seed": acc.round(2).tolist(),
                         "f1_mean": f1.mean(), "f1_std": f1.std(ddof=1) if len(f1) > 1 else np.nan,
                         "dev_mean": 100 * np.mean([runs[s]["best"]["dev_acc"] for s in runs]),
                         "lr": r0["config"]["lr"],
                         "params_trainable": r0["params"]["params_trainable"],
                         "params_excl_head": r0["params"]["params_trainable_excl_head"],
                         "pct_excl_head": r0["params"]["trainable_excl_head_pct"],
                         "peak_mem_gb_train": np.median([runs[s]["peak_mem_alloc_gb"] for s in runs]),
                         "sec_per_step": np.median([runs[s]["train_time_s"] / runs[s]["steps_total"] for s in runs]),
                         "best_step_frac": np.mean([runs[s]["best"]["step"] / runs[s]["steps_total"] for s in runs])})
    return pd.DataFrame(rows)


def equivalence(view, acc):
    out = []
    for lora in ("lora_qv", "lora_all"):
        for t in TASKS:
            a, b = view.get((t, lora), {}), view.get((t, "ft"), {})
            seeds = sorted(set(a) & set(b))
            if len(seeds) < 2:
                continue
            la = np.array([100 * a[s]["test"]["acc"] for s in seeds])
            fa = np.array([100 * b[s]["test"]["acc"] for s in seeds])
            d = la - fa
            n, dbar, sd = len(d), d.mean(), d.std(ddof=1)
            se = sd / np.sqrt(n)
            tcrit = stats.t.ppf(0.95, n - 1)
            lo, hi = dbar - tcrit * se, dbar + tcrit * se
            delta = DELTA[t]
            if se > 0:
                p_low = 1 - stats.t.cdf((dbar + delta) / se, n - 1)
                p_high = stats.t.cdf((dbar - delta) / se, n - 1)
            else:
                p_low = p_high = 0.0 if abs(dbar) < delta else 1.0
            p_tost = max(p_low, p_high)
            if lo > -delta and hi < delta:
                verdict = "equivalent"
            elif lo > -delta:
                verdict = "non-inferior"
            elif hi < -delta:
                verdict = "inferior"
            else:
                verdict = "inconclusive"
            welch = stats.ttest_ind(la, fa, equal_var=False).pvalue
            lev = stats.levene(la, fa).pvalue
            # McNemar pooled over seeds (exact binomial on discordant pairs)
            b01 = b10 = 0
            for s in seeds:
                pa, y = preds(a[s])
                pf, _ = preds(b[s])
                b01 += int(np.sum((pa == y) & (pf != y)))
                b10 += int(np.sum((pa != y) & (pf == y)))
            mcn = stats.binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
            out.append({"lora": lora, "task": t, "n_seeds": n, "d_mean": dbar, "d_sd": sd, "ci90_lo": lo,
                        "ci90_hi": hi, "delta": delta, "p_tost": p_tost, "verdict": verdict, "p_welch": welch,
                        "p_levene": lev, "sd_lora": la.std(ddof=1), "sd_ft": fa.std(ddof=1),
                        "only_lora_right": b01, "only_ft_right": b10, "p_mcnemar": mcn})
    df = pd.DataFrame(out)
    if not df.empty:     # Holm across the three tasks, per LoRA configuration
        df["p_tost_holm"] = np.nan
        for lora, g in df.groupby("lora"):
            order = g["p_tost"].sort_values().index
            m = len(order)
            running = 0
            for i, idx in enumerate(order):
                running = max(running, min(1.0, (m - i) * df.at[idx, "p_tost"]))
                df.at[idx, "p_tost_holm"] = running
    # gap recovered (Eq. 7)
    g = []
    for t in TASKS:
        a = acc.set_index(["task", "method"])
        try:
            ft, ho = a.loc[(t, "ft"), "acc_mean"], a.loc[(t, "head_only"), "acc_mean"]
            for m in ("lora_qv", "lora_all", "bitfit"):
                g.append({"task": t, "method": m, "gap_recovered": (a.loc[(t, m), "acc_mean"] - ho) / (ft - ho)})
        except KeyError:
            pass
    return df, pd.DataFrame(g)


def profiling():
    tr, inf = [], {}
    for p in PROFILES_DIR.glob("*.json"):
        r = json.loads(p.read_text())
        if r.get("debug_tiny"):
            continue
        if r.get("kind") == "train" and r.get("status") == "done":
            parts = r["memory_gb"].get("parts_gb", {})
            tr.append({"method": r["method"], "batch": r["batch_size"], "seq_len": r["seq_len"],
                       "peak_gb": r["peak_alloc_gb"], "step_s": r["step_time_s"]["median"],
                       "fwd_s": r["fwd_s"]["median"], "bwd_s": r["bwd_s"]["median"], "opt_s": r["opt_s"]["median"],
                       "throughput": r["throughput_samples_s"],
                       "energy_j_per_step": (r["energy_j"] or np.nan) / r["steps_timed"], **parts})
        elif r.get("kind") == "train":
            tr.append({"method": r["method"], "batch": r["batch_size"], "seq_len": r["seq_len"], "oom": True})
        elif r.get("kind") == "inference":
            inf[r["method"]] = {"ckpt_mib": r["checkpoint_bytes"] / 2**20,
                                "merge_diff": r.get("merge_max_abs_logit_diff"),
                                **{k + "_ms": v["median_ms"] for k, v in r["latency"].items()}}
    return pd.DataFrame(tr), pd.DataFrame(inf).T


def time_to_target(view, acc):
    rows = []
    for t in TASKS:
        ft = view.get((t, "ft"), {})
        if not ft:
            continue
        ft_best = np.mean([r["best"]["dev_acc"] for r in ft.values()])
        for frac in (0.99, 0.97):
            target = frac * ft_best
            for m in METHODS:
                for s, r in view.get((t, m), {}).items():
                    hit = next((pt for pt in r["curve"] if pt["dev_acc"] >= target), None)
                    rows.append({"task": t, "method": m, "seed": s, "target_frac": frac, "target": target,
                                 "reached": hit is not None,
                                 "time_s": hit["train_time_s"] if hit else np.nan,
                                 "step": hit["step"] if hit else np.nan,
                                 "sec_per_step": r["train_time_s"] / r["steps_total"]})
    return pd.DataFrame(rows)


def ablations(recs, view):
    rank, ffn, data = [], [], []
    for r in recs:
        c = r["config"]
        if c["family"] == "abl_fast_rank":
            rank.append({"r": c["r"], "seed": c["seed"], "acc": 100 * r["test"]["acc"],
                         "params": r["params"]["params_lora_adapter"]})
        elif c["family"] == "abl_fast_ffn":
            ffn.append({"seed": c["seed"], "acc": 100 * r["test"]["acc"], "params": r["params"]["params_lora_adapter"]})
        elif c["family"] == "abl_fast_data":
            data.append({"method": c["base_method"], "n": c["train_size"], "acc": 100 * r["test"]["acc"]})
    for s, r in view.get(("mrpc", "lora_qv"), {}).items():
        rank.append({"r": 8, "seed": s, "acc": 100 * r["test"]["acc"], "params": r["params"]["params_lora_adapter"]})
    for m in ("ft", "lora_qv"):
        r = view.get(("sst2", m), {}).get(0)
        if r:
            data.append({"method": m, "n": r["data"]["n_train"], "acc": 100 * r["test"]["acc"]})
    return pd.DataFrame(rank), pd.DataFrame(ffn), pd.DataFrame(data)


# ------------------------------------------------------------------------------------------ figures
def _style(plt):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.6, "savefig.dpi": 200, "savefig.bbox": "tight"})


def figures(acc, prof, ttt, rank, ffn, data, oracle, spec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    FIGS.mkdir(exist_ok=True)
    made = []

    # Fig 2: accuracy vs trainable params (excl. head), one panel per task
    if not acc.empty:
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=False)
        for ax, t in zip(axes, TASKS):
            a = acc[acc.task == t]
            for _, r in a.iterrows():
                x = max(r.params_excl_head, 1) if r.method != "head_only" else 1
                ax.errorbar(x, r.acc_mean, yerr=r.acc_std, fmt="o", ms=5, color=COLOR[r.method], capsize=2, lw=1,
                            label=LABEL[r.method])
            ax.set_xscale("log")
            ax.set_title(TNAME[t], fontsize=9)
            ax.set_xlabel("Trainable params excl. head")
            ax.set_xticks([1, 1e3, 1e5, 1e7])
            ax.set_xticklabels(["0", "10³", "10⁵", "10⁷"])
        axes[0].set_ylabel("Test accuracy (%)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, ncol=5, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98))
        fig.savefig(FIGS / "fig2_accuracy_vs_params.png")
        plt.close(fig)
        made.append("fig2_accuracy_vs_params.png")

    # Fig 3: memory decomposition at batch 32, length 128
    if not prof.empty and "weights" in prof:
        p = prof[(prof.batch == 32) & (prof.seq_len == 128)].set_index("method")
        ms = [m for m in METHODS if m in p.index]
        parts = [("weights", "Weights", "#bdbdbd"), ("activations_fwd", "Activations", "#257de0"),
                 ("gradients", "Gradients", "#f47230"), ("optimizer_states", "Adam states", "#00b894")]
        fig, ax = plt.subplots(figsize=(4.6, 2.5))
        left = np.zeros(len(ms))
        for key, lab, col in parts:
            vals = np.array([max(p.loc[m, key], 0) for m in ms])
            ax.barh([LABEL[m] for m in ms], vals, left=left, color=col, label=lab, height=0.6,
                    edgecolor="white", linewidth=1)
            left += vals
        for i, m in enumerate(ms):
            ax.text(p.loc[m, "peak_gb"] + 0.05, i, f"peak {p.loc[m, 'peak_gb']:.2f} GB", va="center", fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("GPU memory (GB), batch 32, length 128")
        ax.legend(fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        ax.grid(axis="y", visible=False)
        fig.savefig(FIGS / "fig3_memory.png")
        plt.close(fig)
        made.append("fig3_memory.png")

    # Fig 4: per-step time vs time to target (99% of FT dev), per task
    if not ttt.empty:
        t99 = ttt[ttt.target_frac == 0.99]
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
        for ax, t in zip(axes, TASKS):
            g = t99[t99.task == t]
            ms = [m for m in METHODS if m in set(g.method)]
            med = [g[g.method == m].time_s.median() for m in ms]
            reached = [f"{int(g[g.method == m].reached.sum())}/{len(g[g.method == m])}" for m in ms]
            ax.bar(range(len(ms)), [0 if np.isnan(v) else v for v in med], color=[COLOR[m] for m in ms], width=0.6)
            for i, (v, rr) in enumerate(zip(med, reached)):
                ax.text(i, (0 if np.isnan(v) else v), f"{rr}", ha="center", va="bottom", fontsize=6.5)
            ax.set_xticks(range(len(ms)))
            ax.set_xticklabels([LABEL[m].replace("-", "-\n") for m in ms], fontsize=6.5)
            ax.set_title(TNAME[t], fontsize=9)
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("GPU-seconds to 99% of FT dev")
        fig.savefig(FIGS / "fig4_time_to_target.png")
        plt.close(fig)
        made.append("fig4_time_to_target.png")

    # Fig 5: rank ablation + truncation oracle on MRPC
    if not rank.empty or oracle:
        fig, ax = plt.subplots(figsize=(4.2, 2.6))
        ft = acc[(acc.task == "mrpc") & (acc.method == "ft")]
        if not ft.empty:
            m, s = ft.acc_mean.iloc[0], ft.acc_std.iloc[0]
            ax.axhspan(m - s, m + s, color="#191919", alpha=0.08, lw=0)
            ax.axhline(m, color="#191919", lw=1, ls="--")
            ax.text(1.05, m + 0.3, "Full FT (mean ± sd)", fontsize=7)
        if not rank.empty:
            g = rank.groupby("r").acc.agg(["mean", "std"]).reset_index()
            ax.errorbar(g.r, g["mean"], yerr=g["std"], fmt="o-", color=COLOR["lora_qv"], lw=2, ms=5, capsize=2,
                        label="LoRA-qv trained at rank r")
        orc = [o for o in oracle if o["task"] == "mrpc"]
        if orc:
            ranks = [r for r in orc[0]["test_acc_by_rank"] if r != "full"]
            ys = [100 * np.mean([o["test_acc_by_rank"][r] for o in orc]) for r in ranks]
            ax.plot([int(r) for r in ranks], ys, "s-", color="#f47230", lw=2, ms=4,
                    label="FT update truncated to rank r")
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.7, 1100)
        ax.set_xlabel("Rank r")
        ax.set_ylabel("MRPC test accuracy (%)")
        ax.legend(fontsize=7, frameon=False, loc="lower right")
        fig.savefig(FIGS / "fig5_rank_oracle_mrpc.png")
        plt.close(fig)
        made.append("fig5_rank_oracle_mrpc.png")

    # Fig 6: oracle for all tasks
    if oracle:
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
        for ax, t in zip(axes, TASKS):
            orc = [o for o in oracle if o["task"] == t]
            if not orc:
                continue
            ranks = [r for r in orc[0]["test_acc_by_rank"] if r != "full"]
            ys = [100 * np.mean([o["test_acc_by_rank"][r] for o in orc]) for r in ranks]
            full = 100 * np.mean([o["test_acc_by_rank"]["full"] for o in orc])
            ax.axhline(full, color="#191919", lw=1, ls="--")
            ax.plot([int(r) for r in ranks], ys, "s-", color="#f47230", lw=2, ms=4)
            ax.set_xscale("log", base=2)
            ax.set_title(TNAME[t], fontsize=9)
            ax.set_xlabel("Rank r of truncated FT update")
        axes[0].set_ylabel("Test accuracy (%)")
        fig.savefig(FIGS / "fig6_oracle_all_tasks.png")
        plt.close(fig)
        made.append("fig6_oracle_all_tasks.png")

    # Fig 7: failure cases - every seed on RTE
    if not acc.empty:
        fig, ax = plt.subplots(figsize=(4.2, 2.3))
        a = acc[acc.task == "rte"]
        for i, (_, r) in enumerate(a.iterrows()):
            ys = r.acc_by_seed
            ax.scatter([i] * len(ys), ys, color=COLOR[r.method], s=28, zorder=3, edgecolor="white", linewidth=1)
        ax.axhline(52.7, color="#666666", lw=1, ls=":")
        ax.text(len(a) - 0.5, 53.2, "majority class", fontsize=7, ha="right", color="#666666")
        ax.set_xticks(range(len(a)))
        ax.set_xticklabels([LABEL[m] for m in a.method], fontsize=7)
        ax.set_ylabel("RTE test accuracy (%)")
        ax.grid(axis="x", visible=False)
        fig.savefig(FIGS / "fig7_rte_seeds.png")
        plt.close(fig)
        made.append("fig7_rte_seeds.png")
    return made


def main():
    cfg = load_config()
    TABLES.mkdir(exist_ok=True)
    recs = load()
    view = main_view(recs, cfg)
    acc = accuracy_table(view)
    eq, gap = equivalence(view, acc)
    prof, inf = profiling()
    ttt = time_to_target(view, acc)
    rank, ffn, data = ablations(recs, view)
    oracle = json.loads((RESULTS_DIR / "analysis_oracle.json").read_text())["runs"] \
        if (RESULTS_DIR / "analysis_oracle.json").exists() else []
    spec = json.loads((RESULTS_DIR / "analysis_spectral.json").read_text())["rows"] \
        if (RESULTS_DIR / "analysis_spectral.json").exists() else []

    for name, df in [("main_accuracy", acc), ("equivalence", eq), ("gap_recovered", gap),
                     ("profile_train", prof), ("profile_inference", inf), ("time_to_target", ttt),
                     ("abl_rank", rank), ("abl_ffn", ffn), ("abl_data", data)]:
        if not df.empty:
            df.to_csv(TABLES / f"{name}.csv", index=(name == "profile_inference"))

    summ = {"accuracy": acc.round({"acc_mean": 2, "acc_std": 2, "f1_mean": 2, "f1_std": 2, "dev_mean": 2,
                                   "peak_mem_gb_train": 3, "sec_per_step": 4, "best_step_frac": 3,
                                   "pct_excl_head": 3}).to_dict("records"), "equivalence": eq.round(4).to_dict("records"),
            "gap_recovered": gap.round(3).to_dict("records")}
    if not prof.empty:
        summ["profile"] = prof.round(4).to_dict("records")
    if not inf.empty:
        summ["inference"] = inf.round(3).reset_index().rename(columns={"index": "method"}).to_dict("records")
    if not ttt.empty:
        g = ttt.groupby(["task", "method", "target_frac"]).agg(
            reached=("reached", "sum"), n=("reached", "size"), time_s_median=("time_s", "median"),
            sec_per_step=("sec_per_step", "median")).reset_index()
        summ["time_to_target"] = g.round(2).to_dict("records")
    if not rank.empty:
        summ["abl_rank"] = rank.groupby("r").agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), n=("acc", "size"),
                                                params=("params", "first")).reset_index().round(3).to_dict("records")
    if not ffn.empty:
        summ["abl_ffn"] = {"acc_mean": ffn.acc.mean(), "acc_std": ffn.acc.std(), "n": len(ffn),
                           "params": int(ffn.params.iloc[0]),
                           "qv_same_seeds": float(rank[(rank.r == 8) & rank.seed.isin(ffn.seed)].acc.mean())
                           if not rank.empty else None}
    if not data.empty:
        summ["abl_data"] = data.round(3).to_dict("records")
    if oracle:
        summ["oracle"] = [{"task": t, "n": len([o for o in oracle if o["task"] == t]),
                           "acc_by_rank": {r: round(100 * np.mean([o["test_acc_by_rank"][r] for o in oracle
                                                                    if o["task"] == t]), 2)
                                           for r in oracle[0]["test_acc_by_rank"]}}
                          for t in TASKS if any(o["task"] == t for o in oracle)]
    if spec:
        s = pd.DataFrame(spec)
        s["kind"] = s.method.where(s.method == "ft", "lora")
        s["intr50"] = s.intruders.apply(lambda d: d["eps0.5"])
        s["intr30"] = s.intruders.apply(lambda d: d["eps0.3"])
        s["intr70"] = s.intruders.apply(lambda d: d["eps0.7"])
        agg = s.groupby(["kind", "task"]).agg(stable_rank_median=("stable_rank", "median"),
                                              rank90_median=("rank90", "median"),
                                              energy_top8_median=("energy_top8", "median"),
                                              intruders30_mean=("intr30", "mean"),
                                              intruders50_mean=("intr50", "mean"),
                                              intruders70_mean=("intr70", "mean"),
                                              n_matrices=("matrix", "size")).reset_index()
        summ["spectral"] = agg.round(3).to_dict("records")
        agg.to_csv(TABLES / "spectral.csv", index=False)
    summ["figures"] = figures(acc, prof, ttt, rank, ffn, data, oracle, spec)
    (TABLES / "summary.json").write_text(json.dumps(summ, indent=1, default=lambda o: o.item()
                                                     if hasattr(o, "item") else str(o)))
    print(json.dumps(summ, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
