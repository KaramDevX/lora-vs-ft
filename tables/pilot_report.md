# Phase 0 pilot report

- **bitfit** — status done; dev 0.475, test 0.505 (majority baseline 0.505); peak n/a GB; 0.066 s/step; non-finite losses 0; best at step 5/5
- **ft** — status done; dev 0.475, test 0.505 (majority baseline 0.505); peak n/a GB; 0.134 s/step; non-finite losses 0; best at step 5/5
- **head_only** — status done; dev 0.475, test 0.505 (majority baseline 0.505); peak n/a GB; 0.009 s/step; non-finite losses 0; best at step 5/5
- **lora_all** — status done; dev 0.475, test 0.505 (majority baseline 0.505); peak n/a GB; 0.066 s/step; non-finite losses 0; best at step 5/5
- **lora_qv** — status done; dev 0.475, test 0.505 (majority baseline 0.505); peak n/a GB; 0.113 s/step; non-finite losses 0; best at step 5/5

## Gate checklist

- [ ] All five methods finished with status done
- [ ] FT and both LoRA runs clearly above the majority baseline on dev and test
- [ ] No non-finite losses (else check fp16 / LR)
- [ ] Best step not always the last step (else the epoch budget may be too short)
- [ ] Profiling smoke run: memory parts sum to roughly the peak; step times recorded
- [ ] `length_coverage.json`: every task covers >= 99% of examples at its max_len

Budget re-estimate: needs finished pilot runs and results/length_coverage.json (run `python src/pilot_checks.py`).