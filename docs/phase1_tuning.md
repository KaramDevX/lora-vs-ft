# Phase 1 — learning-rate tuning

## Round 1 — 2026-12-15, Kaggle Version 3 (2x T4), 60 runs, all done, no non-finite losses

Seed 0, best development accuracy per learning rate (SST-2 tuned for 1 epoch; MRPC and RTE for the full 20).
**Bold** = chosen; ↑/↓ = chosen value is the top/bottom of its grid.

| Task | FT | LoRA-qv | LoRA-all | BitFit | Head-only |
| --- | --- | --- | --- | --- | --- |
| SST-2 | **2e-5** 0.936 | **1e-3 ↑** 0.921 | **1e-3 ↑** 0.934 | **3e-3 ↑** 0.916 | **5e-3 ↑** 0.833 |
| MRPC | **1e-5 ↓** 0.860 (tie with 2e-5) | **1e-3 ↑** 0.860 | **1e-4 ↓** 0.885 | **5e-4** 0.860 | **5e-4** 0.728 |
| RTE | **2e-5** 0.796 | **3e-4** 0.764 | **3e-4** 0.788 | **5e-4** 0.748 | **5e-3 ↑** 0.612 |

Full per-LR values: `tables/tuning.csv`. Cost: 5.6 GPU-hours (≈2.9 h on two T4s).

Observations
- 7 of 15 picks sit on a grid edge. On SST-2 the best checkpoint was at or near the last step for most runs:
  1-epoch tuning favours high learning rates, so its picks may be too high for the 3-epoch main runs.
- MRPC development differences between learning rates are ≤ 0.005 for several methods (2 of 400 examples):
  LR selection there is close to noise.
- Too-high learning rates collapse on RTE: LoRA-all at 1e-3 and BitFit at 3e-3 never left 0.500 dev accuracy
  (failure cases for Section 4).

## Decision (2026-12-15)

1. **Re-tune SST-2 at its full 3-epoch budget** (`tune_sst2_full`, 24 runs), with every edge grid extended one step
   upward (LoRA 2e-3, BitFit 1e-2, head-only 1e-2). FT's pick was interior, so its grid is unchanged.
   The 1-epoch round is kept in the repo but no longer decides SST-2 learning rates.
2. **Extend MRPC/RTE edge picks by one step** (`tune_ext`, 4 runs): MRPC FT 5e-6, MRPC LoRA-all 5e-5,
   MRPC LoRA-qv 2e-3, RTE head-only 1e-2.
3. Which families decide each task's LR is set in `configs/experiments.yaml` (`lr_selection`).
4. Consequence to report: tuning budgets are no longer exactly equal (4 vs 5 learning rates on SST-2; one extra
   step for four MRPC/RTE cells). Every extension only follows an edge pick, as pre-specified in the blueprint (Stage 4.2).
