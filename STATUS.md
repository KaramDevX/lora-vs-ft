# Status — 2026-12-15

**Phase 0 pilot passed on Kaggle** (see docs/pilot_log.md). Next: Phase 1 LR tuning (60 runs, ~4.5 GPU-hours).

## Tested offline (tiny random model, synthetic data, CPU)
- All five methods train end to end, directly and through `sweep.py`
- Two-shard tuning sweep (40 runs), automatic LR selection for main and ablations (ties -> smaller LR)
- A2 module variants and A5 scaling variants build with the intended targets, ranks and alphas
- Skip-if-done: re-running a finished family starts nothing
- FT fp16 checkpoints and LoRA adapters saved; test logits saved per run
- `profile_run.py` (CPU path: step times, latency unmerged vs merged, merge check 0.0, checkpoint sizes)
- `collect.py`: runs, tuning, main summary, profiling, inference tables and the pilot report with budget re-estimate
- `tests/check_params.py` on the real roberta-base architecture: LoRA-qv 294,912 adapter params (0.237%),
  LoRA-all 1,327,104, BitFit 102,144 + head, head 592,130; A2 budgets matched; head init identical across methods

## Not testable here (needs a GPU and the Hugging Face Hub)
- Real GLUE loading, tokenisation, `pilot_checks.py`
- CUDA memory decomposition, CUDA-event phase timings, fp16 GradScaler behaviour, pynvml energy

These are exactly what the Kaggle pilot checks.

## Design decisions made while coding (to report in Section 2 / appendix)
- Weight decay 0.01 is not applied to bias and LayerNorm parameters, for every method (BitFit therefore trains without decay)
- Main seed 0 is re-run at the chosen LR, not reused from tuning: SST-2 tuning uses 1 epoch, and the repeat doubles as a determinism check on MRPC/RTE (+~1.5 GPU-hours)
- rsLoRA arm (A5) uses alpha = 2*sqrt(8) = 5.657, so its scale equals ours at r = 8 and the rules differ only as r moves away from 8
- Tie in tuning dev accuracy -> the smaller learning rate wins
