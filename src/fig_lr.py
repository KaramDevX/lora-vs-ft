"""Fig. 4: development accuracy vs learning rate for every method (tuning round 1, seed 0)."""
import json, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import analyze as A

A._style(plt)
rows = {}
for f in glob.glob("results/tune_*.json"):
    r = json.load(open(f)); c = r["config"]
    if r["status"] == "done":
        rows.setdefault((c["task"], c["base_method"]), []).append((c["lr"], 100 * r["best"]["dev_acc"]))
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
for ax, t in zip(axes, A.TASKS):
    for m in A.METHODS:
        v = sorted(rows.get((t, m), []))
        if v:
            ax.plot([a for a, _ in v], [d for _, d in v], "o-", color=A.COLOR[m], lw=2, ms=4, label=A.LABEL[m])
    ax.set_xscale("log"); ax.set_title(A.TNAME[t], fontsize=9); ax.set_xlabel("Learning rate")
axes[0].set_ylabel("Best dev accuracy (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=5, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98))
fig.savefig("figures/fig4_lr_sensitivity.png")
print("ok")
