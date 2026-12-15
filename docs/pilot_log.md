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
