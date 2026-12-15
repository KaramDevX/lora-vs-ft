"""Phase 0 data checks (CPU only, needs internet for the Hub):
  - max_len covers >= 99% of tokenised training examples for each task
  - dev carve is created and saved to splits/{task}.json, with the expected sizes
Writes results/length_coverage.json (used by collect.py for the GPU-hour re-estimate).

Example:
  python src/pilot_checks.py
"""
import json

import numpy as np

import data as data_mod
from common import RESULTS_DIR, SPLITS_DIR, load_config, write_json_atomic


def main():
    cfg = load_config()
    out = []
    for task, t in cfg["tasks"].items():
        cov = data_mod.length_coverage(task, t, cfg["model"])
        d = data_mod.load_task(task, t, cfg["model"], cfg["split_seed"])
        split = json.loads((SPLITS_DIR / f"{task}.json").read_text())
        labels = np.array(d["dev"]["labels"])
        cov.update(n_train_after_carve=d["meta"]["n_train"], n_dev=d["meta"]["n_dev"],
                   n_test=d["meta"]["n_test"], dev_pos_frac=float(labels.mean()),
                   dataset_fingerprint=d["meta"]["dataset_fingerprint"], split_file=f"splits/{task}.json",
                   nested_order_len=len(split["nested_order"]))
        flag = "OK" if cov["covered_frac"] >= 0.99 else "RAISE max_len"
        print(f"{task}: max_len {t['max_len']} covers {cov['covered_frac']:.4f} (p99 {cov['p99']}) -> {flag}; "
              f"train {cov['n_train_after_carve']}, dev {cov['n_dev']}, test {cov['n_test']}")
        out.append(cov)
    write_json_atomic(RESULTS_DIR / "length_coverage.json", out)


if __name__ == "__main__":
    main()
