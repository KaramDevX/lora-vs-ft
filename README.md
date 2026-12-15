# LoRA vs full fine-tuning on RoBERTa-base

Research question: can LoRA match full fine-tuning (FT) while reducing compute?
RoBERTa-base on GLUE SST-2, MRPC and RTE; five methods (FT, LoRA-qv, LoRA-all, BitFit, head-only),
pre-declared equivalence margins, measured memory/time, rank and module ablations,
a rank-truncation oracle and time-to-target costing.

Every run writes one JSON to `results/`. Every table comes from `src/collect.py`.
No number in the paper is typed by hand.

## Documents

- [`docs/blueprint.md`](docs/blueprint.md): the full research and writing plan (hypotheses, design, analyses, schedule)
- [`docs/paper_draft.md`](docs/paper_draft.md): paper draft so far (Sections 1.2-1.3, Fig. 1)
- [`docs/citation_ledger.md`](docs/citation_ledger.md): what each reference is cited for, with locators

These are exports of the live working documents; they are refreshed in the repo at each phase.

## Layout

```
configs/experiments.yaml   all tasks, methods, LR grids, run families, profiling grid
src/train.py               one run -> results/<name>.json (+ preds/, ckpts/)
src/sweep.py               expands run families, skips finished runs, shards across GPUs
src/profile_run.py         fixed-shape memory/time profiling -> profiles/
src/collect.py             results/ + profiles/ -> tables/
src/pilot_checks.py        max_len coverage + dev/test split check -> splits/, results/length_coverage.json
tests/check_params.py      offline parameter-count and paired-init check
```

## Setup

```bash
pip install -r requirements.txt
python tests/check_params.py          # offline; expects 294,912 LoRA-qv adapter params
```

Smoke test without a GPU or internet (tiny random model, synthetic data):

```bash
python src/sweep.py --families pilot --debug_tiny --epochs 4
python src/collect.py
```

Move the debug outputs out of `results/` and `preds/` afterwards (they are labelled `debug_tiny`
in their records, but keeping them separate avoids confusion).

## Phase 0 — pilot on Kaggle

Kaggle settings: GPU **T4 x2**, **Internet on** (needs a phone-verified account).

**1. Get the code and install.**

```bash
!git clone https://github.com/<you>/lora-vs-ft.git
%cd lora-vs-ft
!pip install -q -r requirements.txt
```

**2. Data checks (CPU, ~2 min).** Creates the dev splits and checks max_len coverage.

```bash
!python src/pilot_checks.py
```

Every task must print `OK` (≥ 99% of examples fit in max_len). Commit `splits/*.json` to the repo:
the split is then fixed for the rest of the study.

**3. Pilot runs: every method once on RTE, seed 0, mid-grid LR.** Two GPUs, one process each:

```bash
%%bash
CUDA_VISIBLE_DEVICES=0 python src/sweep.py --families pilot --shard 0 --nshards 2 > pilot0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python src/sweep.py --families pilot --shard 1 --nshards 2 > pilot1.log 2>&1 &
wait
tail -n 3 pilot0.log pilot1.log
```

The `wait` matters: in **Save & Run All** mode the session ends when the last cell ends,
which would kill background jobs without it.

**4. Profiling smoke run** (nothing else running on the GPUs, so timings are clean):

```bash
!CUDA_VISIBLE_DEVICES=0 python src/profile_run.py --methods ft lora_qv --batch_sizes 32 --seq_lens 128 --repeats 1
```

**5. Collect and check the gate.**

```bash
!python src/collect.py
!cat tables/pilot_report.md
```

`tables/pilot_report.md` lists each method's dev/test accuracy against the majority baseline,
peak memory, seconds per step, non-finite losses and best step, then re-estimates GPU-hours
for the whole plan from the measured tokens/s. The gate:

- all five methods `done`
- FT and both LoRA runs clearly above the majority baseline (~53% on RTE)
- no non-finite losses
- best step not always the last step
- profiling memory parts roughly add up to the peak
- every task covers ≥ 99% of examples at its max_len

## Later phases (same pattern)

```bash
# Phase 1: LR tuning (60 runs), one %%bash cell
CUDA_VISIBLE_DEVICES=0 python src/sweep.py --families tune --shard 0 --nshards 2 > tune0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python src/sweep.py --families tune --shard 1 --nshards 2 > tune1.log 2>&1 &
wait

# Phase 2: main seeds (LR chosen automatically from tuning) + full profiling grid
python src/sweep.py --families main --shard 0 --nshards 2   # and shard 1 on GPU 1
python src/profile_run.py                                    # one GPU, nothing else running

# Phase 3: ablations
python src/sweep.py --families a1_rank a2_modules a3_datasize --shard 0 --nshards 2
```

`python src/sweep.py --families <f> --dry_run` lists the runs without starting them.
Runs needing a tuned LR are skipped with a message until the `tune` family is finished.

## Running a phase on Kaggle (current setup)

The notebook "lora-vs-ft pilot" (GPU T4 x2, Internet on, Kaggle secret `GITHUB_TOKEN` attached) has one cell:

```
!cd /kaggle/working && rm -rf lora-vs-ft && git clone -q https://github.com/KaramDevX/lora-vs-ft.git && python lora-vs-ft/scripts/kaggle_run.py tune
```

Replace `tune` with the phase (`main`, `a1_rank a2_modules a3_datasize`, `profile`) and use Save Version → Save & Run All.
`scripts/kaggle_phase.sh` runs both GPUs, pushes partial results every 30 minutes and final results at the end
(results/, preds/, profiles/, tables/, splits/, logs/). Runs already in the repo are skipped.
The secret is a fine-grained token limited to this repository (Contents: read and write).

## Keeping results between Kaggle sessions

Sessions stop after 12 hours and idle time still uses quota. Finished runs are never redone:
`sweep.py` skips any run whose JSON says `done`. To carry results across sessions:

1. Run long jobs with **Save Version → Save & Run All**. It runs without the browser open,
   and everything in `/kaggle/working` is kept as the version's output.
2. In the next session, add that output as an input and copy it back before launching:
   `cp -r /kaggle/input/<prev-output>/lora-vs-ft/{results,preds,ckpts,profiles} .`
3. Also push `results/` and `profiles/` (small JSONs) to GitHub after each phase.
   `ckpts/` (~3.3 GB of FT checkpoints) stays on Kaggle or your laptop, not in git.

## Rules that keep the study valid

- All memory and timing numbers come from **one GPU type** (Kaggle T4). Do not profile on a laptop or a rented GPU.
- Accuracy runs may run anywhere; time-to-target uses steps × the profiled step time on the T4.
- Test metrics are read once per run, at the best-dev checkpoint. Never choose anything by test accuracy.
- Do not re-run a seed because its result looks bad. Every seed is reported.
- Change settings only in `configs/experiments.yaml`, and log any change made after Phase 1 in the paper's appendix.
