# Pilot log

## Run 1 — 2026-12-15, Kaggle "lora-vs-ft pilot" Version 1 (GPU T4 x2), commit 3d5aeec

Environment: Python 3.13, torch 2.11.0+cu130, transformers 5.20.2, peft 0.21.2, datasets 4.8.5, 2x Tesla T4 15 GB, driver 580.178.04.
Total run time 810 s.

| Method | Status | Dev acc | Test acc | Peak mem (GB) | s/step | Best step / total |
| --- | --- | --- | --- | --- | --- | --- |
| FT (lr 2e-5) | done | 0.776 | 0.744 | 3.25 | 0.157 | 770 / 2800 |
| BitFit (lr 1e-3) | done | 0.772 | 0.791 | 1.77 | 0.089 | 1330 / 2800 |
| Head-only (lr 1e-3) | done | 0.604 | 0.563 | 0.80 | 0.042 | 2450 / 2800 |
| LoRA-qv | failed | | | | | |
| LoRA-all | failed | | | | | |

RTE test majority baseline: 0.527.

Profiling (FT, batch 32, length 128): peak 3.22 GB; step 0.207 s (forward 0.046, backward 0.108, optimizer 0.053);
memory after load 0.47 GB, forward activations +1.72 GB, gradients 0.55 GB, Adam states 0.95 GB; 155 samples/s;
inference 24.9 ms (batch 1) / 50.6 ms (batch 32); FT checkpoint 475.5 MiB.

### Problems found and fixed
1. **LoRA runs failed:** Kaggle's image has torchao 0.10.0, which peft 0.21.2 rejects with an ImportError while
   building any LoRA layer. Fix: `methods._disable_peft_torchao()` tells peft torchao is absent (we never use it).
   Reproduced locally with torchao 0.10.0 and verified the fix.
2. **`pilot_checks.py` failed:** datasets 4 returns Column objects, which transformers 5 tokenizers reject.
   Fix: convert columns to lists. (Training was unaffected: `map` passes plain lists.)
3. Cosmetic: integer fields printed as floats in the pilot report.

### Early observations (one seed, not results)
- FT peaked at epoch 5.5 of 20 on RTE; dev then declined, so best-dev selection matters.
- BitFit beat FT on RTE test with one seed (0.791 vs 0.744). Single-seed RTE differences of this size are within
  the expected seed spread; the main runs will tell.
- Head-only barely beats the majority baseline, so the floor is low and "gap recovered" will be well defined.

## Run 2 — 2026-12-15, Version 2 "Phase 0 pilot rerun (LoRA fix)", commit 47dca38

Same environment as run 1. Total run time 1,418 s. **Gate passed.**

### Data checks
| Task | max_len | Coverage | p99 length | Train / dev / test |
| --- | --- | --- | --- | --- |
| SST-2 | 128 | 100.0% | 45 | 65,349 / 2,000 / 872 |
| MRPC | 256 | 100.0% | 82 | 3,268 / 400 / 408 |
| RTE | 256 | 99.92% | 196 | 2,240 / 250 / 277 |

### Pilot runs (RTE, seed 0, mid-grid LR, 20 epochs = 2,800 steps)
| Method | Dev acc | Test acc | Peak mem (GB) | s/step | Best step |
| --- | --- | --- | --- | --- | --- |
| FT (2e-5) | 0.772 | 0.755 | 3.25 | 0.161 | 1750 |
| LoRA-qv (5e-4) | 0.756 | 0.765 | 1.97 | 0.099 | 1470 |
| LoRA-all (5e-4) | 0.752 | 0.758 | 2.80 | 0.159 | 2450 |
| BitFit (1e-3) | 0.772 | 0.780 | 1.77 | 0.090 | 1680 |
| Head-only (1e-3) | 0.604 | 0.563 | 0.80 | 0.044 | 2450 |

Majority baseline 0.527. No non-finite losses. One seed each: these are smoke-test numbers, not results.

### Profiling smoke run (batch 32, length 128, T4)
| | FT | LoRA-qv |
| --- | --- | --- |
| Peak allocated memory | 3.22 GB | 1.92 GB (−40%) |
| Weights / fwd activations / grads / Adam states (GB) | 0.47 / 1.72 / 0.55 / 0.95 | 0.47 / 1.31 / 0.003 / 0.007 |
| Step time (fwd / bwd / opt), s | 0.219 (0.050 / 0.117 / 0.053) | 0.148 (0.064 / 0.081 / 0.002) (−33%) |
| Throughput | 146 samples/s | 217 samples/s |
| Energy per 300 steps | 4,346 J | 2,944 J |
| Inference, batch 1 / 32 | 23.0 / 56.2 ms | unmerged 31.3 / 62.7 ms; merged 24.6 / 57.3 ms |
| Checkpoint | 475.5 MiB | 3.4 MiB |
| Merge check | — | max logit difference 8.2e-8 |

Early signals worth tracking (not claims yet): the per-step saving (−33%) sits right at the ~2/3 compute ceiling;
LoRA's forward pass is slower than FT's (+29%) and its backward faster (−30%); unmerged LoRA adds ~36% latency at
batch 1, which merging removes.

### Issues found in run 2
1. **Same-seed runs were not reproducible.** FT seed 0 gave test 0.744 (run 1) vs 0.755 (run 2); BitFit 0.791 vs 0.780;
   head-only matched exactly. Cause: `CUBLAS_WORKSPACE_CONFIG` was set after CUDA was first initialised (the
   environment capture touches CUDA first), and deterministic algorithms were not enforced.
   Fix: set the variable at import time in `common.py` and call `torch.use_deterministic_algorithms(True, warn_only=True)`.
   The main family re-runs seed 0, so tune-vs-main seed-0 pairs will confirm the fix on GPU.
2. LoRA-all and head-only peaked late (epoch 17.5 of 20). Not a gate failure; watch `best_step` in tuning and extend
   epochs for all methods if LoRA keeps peaking in the last 10% of training.

### Budget re-estimate (from measured RTE tokens/s)
tune 4.5 h · main 6.1 h · A1 2.6 h · A2 2.1 h · A3 0.5 h = **15.8 GPU-hours**, plus ~1.5 h profiling grid.
With both T4s in parallel, about 9 hours of Kaggle quota (quota counts session time, not GPUs).
Kaggle GPU used so far: ~38 minutes.
