# LoRA vs full fine-tuning — research and writing blueprint

Dec 14, 2026 · @Karam

## Overview and locked decisions

The study tests LoRA against full fine-tuning (FT) on RoBERTa-base across three GLUE tasks of very different size (SST-2, MRPC, RTE). It answers the research question on two axes at once: task quality, judged by a pre-declared equivalence margin, and measured compute (trainable parameters, peak GPU memory, step time, checkpoint size). Ablations then explain *why* the result comes out as it does.

**Research question (C4).** Can LoRA achieve performance comparable to full fine-tuning while reducing computational requirements?

**Core design in one line.** 1 backbone × 3 tasks × 5 methods × 3–5 seeds, plus 4 ablation families, a rank-truncation oracle, time-to-target costing and spectral analysis, all on one 16 GB GPU.

| Decision | Locked choice | Reason in one line |
| --- | --- | --- |
| Backbone | RoBERTa-base (125M) | Hu et al. report RoBERTa-base GLUE numbers, so the main result has a published reference point; Shuttleworth et al. also study RoBERTa spectra |
| Tasks | SST-2 (67k), MRPC (3.7k), RTE (2.5k) | Spans high-data to low-data; low-data is where FT is least stable and the gap is most interesting |
| Methods | Full FT, LoRA (r=8, Wq+Wv), LoRA-all-linear, BitFit, head-only | Upper reference, the method under test, a stronger LoRA, a cheaper PEFT rival, a floor |
| "Comparable" | LoRA mean within δ = 1.0 accuracy point of FT, tested by TOST equivalence | Turns a vague word into a falsifiable claim |
| "Reduced compute" | Measured peak memory, step time, trainable params, checkpoint MB, all logged by the same code | Claims rest on measurements, not on parameter counts alone |
| Seeds | 3 (SST-2), 5 (MRPC, RTE) | Small dev sets: 1 RTE example ≈ 0.36 points |
| Hardware assumption | One NVIDIA T4 16 GB (Kaggle or Colab), fp16 mixed precision | Free and reproducible; T4 has no bf16 |
| Stretch track | Decoder model (Qwen2.5-0.5B) on a generation task | Only if the core track finishes early; tests the regime where LoRA is known to lag |

**Hypotheses at a glance** (full statements in Stage 2):

1. H1 — On SST-2 and MRPC, LoRA r=8 is equivalent to FT within δ = 1.0.
2. H2 — On RTE, LoRA is at least equivalent to FT and has lower seed variance.
3. H3 — LoRA cuts peak training memory, but by far less than the >99% parameter reduction, because activations dominate at this model size.
4. H4 — LoRA cuts step time only modestly (under \~30%), because the forward pass and activation gradients still run through the frozen weights.
5. H5 — Accuracy saturates at low rank (r ≈ 4–8) on these tasks.
6. H6 — Even when accuracy matches, LoRA and FT updates differ structurally (rank of ΔW, intruder dimensions).

H3, H4 and H6 are the analysis payload: they let the paper say *where* LoRA's savings come from and where "comparable" stops being the whole story.

## Stage 0 — Benchmark: what to take from the sample paper

The sample (HAT-4D, Li et al., arXiv 2606.28215) is a \~14-page LNCS/ECCV-style paper whose weight sits in Method (\~29%) and Experiments (\~30%). Our paper copies that weighting and its exhibit conventions, but folds its six sections into the four the assignment requires.

**Section mapping and target proportions** (sample measured from its page spans; our share is of body text, excluding references):

| Sample section | Sample pages | Sample share | Our section | Our share |
| --- | --- | --- | --- | --- |
| Abstract + 1 Introduction | \~1.7 | \~12% | 1 Introduction and Background | \~25% (intro \~10%, background/lit review \~15%) |
| 2 Related Work (3 themed subsections) | \~2.0 | \~15% | (merged into 1) |  |
| 3 Method (formal definitions) | \~4.0 | \~29% | 2 Research Question and Methodology | \~30% |
| 4 Benchmark and Metrics | \~1.5 | \~11% | (merged into 2) |  |
| 5 Experiment (setting, main, ablations) | \~4.0 | \~30% | 3 Experimental Results and Analysis | \~38% |
| 6 Conclusion (incl. limitations, failure figure) | \~0.4 | \~3% | 4 Conclusion and References | \~7% |

We give Results more weight than the sample (38% vs 30%) because the rubric rewards critical analysis, and our method is simpler than theirs.

**Conventions to mirror, and where each lands in our paper:**

- **Abstract shape**: context → gap → what we do → headline numbers → one ablation finding. Ours: \~180 words with at least three numbers (accuracy gap, memory saving, step-time saving).
- **Intro closes with a numbered contribution list** "(1)… (2)… (3)…". Ours: (1) controlled LoRA-vs-FT comparison with equivalence testing; (2) measured, decomposed efficiency profile; (3) ablations plus spectral analysis explaining the result.
- **Each related-work theme ends with a positioning sentence** ("In this work, we…"). Ours: three themes (PEFT families; the low-rank hypothesis; LoRA-vs-FT evidence), each closing with how our study relates.
- **Method opens with a roadmap paragraph** ("The remainder of this section is organized as follows") and uses **formal notation** (their G = (O, E, R)). Ours: the LoRA reparameterisation, the memory model and the equivalence test as numbered equations.
- **Bold run-in paragraph heads** ("Baselines.", "Overall quality.", "Key Module Ablation."). Use the same in Methodology and Results.
- **Main table** with grouped column headers, ↑/↓ on every metric, a reference row (their "Ideal"), ablated variants listed under the full method. Ours: Table 1 groups "Task performance" and "Efficiency", with a "Hu et al. (reported)" reference row.
- **Ablation table as (a)/(b) sub-tables** plus a **line plot of a budget variable** (their human-intervention frequency). Ours: (a) rank, (b) target modules; line plots for rank and for training-set size.
- **Honest reporting of unfavourable results**: they state IKG slightly *hurts* CLIP/FVD and give a reason. We do the same wherever LoRA loses.
- **Failure-case figure inside the conclusion's limitations**. Ours: RTE seed-collapse plot plus a short error-example table.
- **Captions** open with a bold phrase, then 1–3 sentences saying what to notice.

**Where we deliberately exceed the sample.** It reports single numbers with no seeds, variance or significance tests. Our plan reports mean ± std over seeds, confidence intervals and equivalence tests. That gap is the cheapest way to score on "rigorous experimental methodology".

## Stage 1 — Literature review plan (feeds paper Section 1)

The review builds one argument in four steps: full FT is costly → PEFT families trade parameters for quality in different ways → LoRA rests on a low-rank hypothesis → recent evidence says "comparable" holds only under conditions, which our experiment tests at small scale.

### 1.1 What will be said, theme by theme

| # | Theme | Core claim to make | Papers | Positioning sentence that closes it |
| --- | --- | --- | --- | --- |
| T1 | Cost of full fine-tuning | Pretrain-then-finetune is standard; FT updates every weight, so each task needs a full model copy and Adam needs \~16 bytes per trainable parameter in mixed precision | Liu et al. 2019 (RoBERTa); Wang et al. 2018 (GLUE) | "We measure these costs directly rather than infer them from parameter counts." |
| T2 | PEFT families | Four families: adapters (add modules, add latency), soft prompts (consume sequence length), selective tuning (BitFit), reparameterisation (LoRA). A unified view treats them as modifications of hidden states | Houlsby et al. 2019; Li & Liang 2021; Lester et al. 2021; Ben Zaken et al. 2022; He et al. 2022 | "We include BitFit as the selective-tuning rival and leave adapters/prompts out of scope (reason stated)." |
| T3 | Low-rank hypothesis and LoRA | Fine-tuning has low intrinsic dimension; Hu et al. hypothesise ΔW is low-rank and parameterise it as BA. Merged weights add no inference latency | Li et al. 2018; Aghajanyan et al. 2021; Hu et al. 2021 | "We test the hypothesis directly by measuring the spectrum of the FT update ΔW." |
| T4 | Is LoRA really comparable? | Evidence is conditional: matches on GLUE (Hu); learns less but forgets less on code/math, with FT updates 10–100× higher rank (Biderman); equal accuracy can hide different solutions, "intruder dimensions" (Shuttleworth); matches FT for small-to-medium SFT when applied to all layers, falls behind once data exceeds LoRA capacity (Schulman et al. 2025) | Hu et al. 2021; Biderman et al. 2024; Shuttleworth et al. 2024 (NeurIPS 2025); Schulman et al. 2025 | "Most evidence comes from 7B+ models on large GPUs; we ask whether the same conditions appear in a small, fully controlled setting with measured costs." |
| T5 (short) | LoRA variants | QLoRA (4-bit base), AdaLoRA (adaptive rank), DoRA (magnitude/direction), rsLoRA (rank-stable scaling α/√r) | Dettmers et al. 2023; Zhang et al. 2023; Liu et al. 2024; Kalajdzievski 2023 | "rsLoRA matters to our rank ablation: we hold α/r fixed and flag this choice." |

The gap the review must end on: published LoRA-vs-FT claims usually (a) report trainable-parameter counts as the efficiency metric, (b) report single runs, and (c) use large models. Our study fills the cheap end of that space with measured efficiency, seeds and an equivalence test.

### 1.2 Mathematics to present (numbered equations)

1. Full fine-tuning: W = W₀ + ΔW, every entry of ΔW ∈ ℝ^{d×k} trainable.
2. LoRA reparameterisation (the paper's Eq. 1):

```latex
h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x, \quad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d,k)
```

3. Initialisation: A random Gaussian, B = 0, so ΔW = 0 at step 0 and training starts from the pretrained function.
4. Parameter count per adapted matrix: r(d + k). For RoBERTa-base (d = k = 768, 12 layers), r = 8 on Wq and Wv gives 2 × 12 × 8 × 1536 = 294,912 parameters (\~0.24% of 125M).
5. Merge for inference: W = W₀ + (α/r)BA, so no extra latency (we verify this empirically in Stage 5).
6. Why savings are partial (sets up H3/H4): gradients still flow *through* W₀ to earlier layers, so the forward pass and activation gradients cost the same; only weight-gradient computation and optimizer state shrink.

### 1.3 Why this stage exists

The rubric requires background, key principles and ≥2 related papers. T3 and T4 do more: each later hypothesis (H3–H6) is grounded in a cited claim, so the results section can say "consistent with" or "contrary to" a named paper.

### 1.4 How it will be executed

1. Read Hu et al. §1–4, §7 and Appendix D first (hyperparameters, RoBERTa setup).
2. Read Biderman et al. §4 and the rank-spectrum analysis, Shuttleworth et al. §3–4 (their Algorithm 1 for intruder dimensions), and the Thinking Machines post.
3. For each paper fill one row of a citation ledger: claim, page/section, model scale, whether our setup can test it.
4. Skim the rest for one sentence each.
5. Write Section 1 only after the main results exist, so the review foreshadows what we actually found.

## Stage 2 — Research question, hypotheses and operational definitions

The question is made falsifiable by fixing, before any run, what "comparable" and "reduced compute" mean numerically. Everything here goes into Section 2.1 of the paper, written in the past tense as a pre-declared protocol.

### 2.1 Operational definition of "comparable"

Let d = mean(LoRA) − mean(FT) over seeds on the held-out evaluation split. LoRA is **equivalent** to FT if the 90% confidence interval of d lies entirely inside \[−δ, +δ\] (two one-sided tests, TOST, at α = 0.05):

```latex
H_{0}^{(1)}: d \le -\delta \qquad H_{0}^{(2)}: d \ge +\delta \qquad \text{equivalence if both are rejected}
```

Margins, fixed now: **δ = 1.0 point** for SST-2 and MRPC; **δ = 2.0 points** for RTE, because its 277-example split makes one example worth 0.36 points and RTE seed spread on RoBERTa-base is typically over 1 point.

Every comparison ends in exactly one of four verdicts, so no result is left uninterpreted:

| Verdict | Condition on the 90% CI of d |
| --- | --- |
| Equivalent | Inside \[−δ, +δ\] |
| Non-inferior | Lower bound > −δ, upper bound > +δ (LoRA possibly better) |
| Inferior | Upper bound < −δ |
| Inconclusive | CI crosses −δ and is too wide to decide (report the width; this is a power limitation, not a finding) |

### 2.2 Operational definition of "reduced compute"

For each efficiency metric m, report the relative saving s = 1 − m(LoRA) / m(FT), measured in the same script, same GPU, same batch and sequence length. The metrics (protocol in Stage 5): trainable parameters, peak allocated GPU memory, median optimizer-step time, throughput, time-to-best-checkpoint, checkpoint size on disk, inference latency (merged and unmerged).

### 2.3 Hypotheses (stated in the paper, then accepted or rejected in Section 3)

| ID | Hypothesis | Test | Grounded in |
| --- | --- | --- | --- |
| H1 | LoRA (r=8, Wq+Wv) is equivalent to FT on SST-2 and MRPC | TOST, δ = 1.0 | Hu et al. 2021 |
| H2 | On RTE, LoRA is at least non-inferior to FT and has lower seed variance | TOST, δ = 2.0; Levene / F-test on variances | Hu et al. 2021; FT instability on small data |
| H3 | LoRA reduces peak training memory, but the saving is far below the >99% parameter reduction and shrinks as batch × sequence length grows | Measured memory vs analytic model (Stage 7.3) | Memory accounting (Stage 1, Eq. 6) |
| H4 | LoRA's step-time saving is modest (< 30%) | Median step time over ≥ 200 steps | Hu et al. report \~25% training speed-up on GPT-3 |
| H5 | Accuracy saturates by r ≈ 4–8; Wq+Wv at a fixed budget beats a single matrix at higher rank | Rank and module ablations | Hu et al. §7, Tables 5–6 |
| H6 | The FT update ΔW has a much higher effective rank than r, and LoRA introduces intruder dimensions that FT does not, even when accuracy matches | Spectral analysis (Stage 7.4) | Biderman et al. 2024; Shuttleworth et al. 2024 |
| H7 (secondary) | The LoRA–FT gap, if any, is largest at small training-set sizes — or the reverse | Data-size ablation on SST-2 | Schulman et al. 2025 (capacity argument) |

H7 is written as two-sided on purpose: the literature predicts opposite directions (FT overfits small data vs LoRA runs out of capacity on large data), so either outcome is informative.

Two further hypotheses come from the added analyses (protocols in 7.8 and 7.9):

- **H8** — Full fine-tuning's update is functionally low-rank: truncating it to rank r ≤ 64 keeps ≥ 99% of its accuracy. If LoRA-qv at the same r falls short while the truncated version does not, LoRA's gap is an optimisation gap, not a capacity gap.
- **H9** — LoRA's saving in compute-to-target-accuracy is smaller than its per-step saving, and may disappear on the small tasks where it needs more epochs.

* **H10** — At a matched parameter budget, FFN-only LoRA matches or beats attention-only (Wq + Wv) LoRA, as Schulman et al. report for LLMs (tested by A2). Consequence for reporting: H1/H2 verdicts are given for both LoRA-qv (M2, the Hu et al. replication) and LoRA-all (M3), and the paper's answer to the research question rests on the better LoRA configuration, so an attention-only baseline cannot understate LoRA.

### 2.4 Why this stage exists

Graders look for rigorous methodology. A margin fixed in advance prevents the common move of calling any small gap "comparable" after seeing the numbers, and the four-verdict table forces honest reporting of weak results.

## Stage 3 — Experimental design: models, data, methods, baselines

The core experiment is a **paired design**: for a given seed, every method starts from the same classifier-head initialisation and sees the same data order, so differences between methods are measured within seed, not across noise. This goes into Section 2.2–2.3 of the paper.

### 3.1 Models

| Tier | Model | Params | Status | Why |
| --- | --- | --- | --- | --- |
| Core | `roberta-base` | \~125M | Required | Published LoRA and FT GLUE numbers exist for it (Hu et al. Table 2); fits FT on a T4 |
| Optional scale check | `roberta-large` | \~355M | Only RTE + MRPC, 3 seeds | Tests whether the gap changes with scale; FT still fits a T4 at batch 16, length 128, fp16 |
| Stretch | `Qwen/Qwen2.5-0.5B` | \~0.5B | Only if core is done by the gate in Stage 10 | Generative regime where LoRA is reported to lag (Biderman et al.) |

### 3.2 Datasets and splits

GLUE test labels are hidden, so the official validation set becomes our **test** set and a **dev** set is carved from train for all selection. Hu et al. selected on validation; we do not, so our numbers may sit slightly below theirs. State this in the paper as a deliberate rigor choice.

| Task | Type | Train (official) | Our dev (carved, stratified) | Our test (= official validation) | Primary metric | Secondary |
| --- | --- | --- | --- | --- | --- | --- |
| SST-2 | Sentiment, single sentence | 67,349 | 2,000 | 872 | Accuracy | Macro-F1 |
| MRPC | Paraphrase, sentence pair | 3,668 | 400 | 408 | Accuracy (matches Hu) | F1 (GLUE standard) |
| RTE | Entailment, sentence pair | 2,490 | 250 | 277 | Accuracy | — |

Split protocol: carve dev once with a fixed `split_seed = 42`, save the example indices to `splits/{task}.json`, and reuse them for every method and training seed. Verify counts after loading the GLUE copy on the Hugging Face Hub; record its revision hash.

### 3.3 Methods compared

| ID | Method | What trains | Approx. trainable params (excl. / incl. 592k head) | Role in the argument |
| --- | --- | --- | --- | --- |
| M1 | Full FT | Everything | \~124.6M / same | Upper reference: the thing LoRA must match |
| M2 | LoRA-qv (r=8) | A, B on Wq, Wv; head | 295k / 887k | The method under test, Hu et al.'s configuration |
| M3 | LoRA-all (r=8) | A, B on Wq, Wk, Wv, Wo, FFN in/out; head | 1.33M / 1.92M | Tests the "apply LoRA to all layers" advice (Schulman et al. 2025) |
| M4 | BitFit | All bias terms; head | \~0.1M / \~0.7M (count in code) | Competing PEFT at similar budget: is low rank what matters, or just few parameters? |
| M5 | Head-only (linear probe) | Classifier head | 0 / 592k | Floor: how much does adapting the encoder buy at all? |

The head (dense 768×768 + output 768×2) is larger than the LoRA-qv adapters themselves. The paper must report both columns; Hu et al. count adapters only, which flatters the ratio.

### 3.4 Out of scope, stated with reasons

Adapters (Houlsby) and prefix/prompt tuning are excluded to keep the seed budget affordable; BitFit stands in as the non-low-rank PEFT rival. QLoRA is excluded from the core track because quantising a 125M model saves little and confounds the comparison; it enters only in the stretch track.

### 3.5 Why this design answers the question

Three task sizes test whether "comparable" depends on data regime. Five methods bracket LoRA between a ceiling and a floor, so "LoRA reaches X% of the FT–floor gap" becomes a reportable number:

```latex
\text{Gap recovered} = \frac{\text{Acc}_{\text{LoRA}} - \text{Acc}_{\text{head-only}}}{\text{Acc}_{\text{FT}} - \text{Acc}_{\text{head-only}}}
```

## Stage 4 — Hyperparameters and fairness protocol

Every method gets the same tuning budget (4 learning rates, chosen on dev with seed 0) and the same training budget, so no result can be blamed on one method being under-tuned. The learning-rate sweep doubles as a free sensitivity analysis for the paper.

### 4.1 Shared settings (identical for every method)

| Setting | Value | Note |
| --- | --- | --- |
| Optimizer | AdamW, β = (0.9, 0.999), ε = 1e-8 |  |
| Weight decay | 0.01 | Same for all; avoids a method-specific confound |
| Schedule | Linear decay, warmup 6% of steps | Hu et al. use 0.06 warmup |
| Gradient clipping | 1.0 |  |
| Precision | fp16 mixed precision (fp32 master weights) | T4 has no bf16; record if any run hits overflow/NaN |
| Batch size | 32 (SST-2), 16 (MRPC, RTE) | Fixed across methods so memory/time are comparable |
| Max sequence length | 128 (SST-2), 256 (MRPC, RTE) | Confirm each covers ≥ 99% of tokenised examples; dynamic padding on, `group_by_length` off |
| Epoch budget | 3 (SST-2), 20 (MRPC, RTE) | Generous on small tasks because LoRA converges more slowly (Hu used 30–80 epochs) |
| Evaluation | Dev every 500 steps (SST-2) / every epoch (MRPC, RTE) |  |
| Checkpoint selection | Best dev accuracy; test is read once at that checkpoint | Test is never used for any decision |
| Model dropout | 0.1 (RoBERTa default) |  |

### 4.2 Method-specific settings

| Method | Learning-rate grid (4 values, tuned on dev, seed 0) | Other |
| --- | --- | --- |
| Full FT | 1e-5, 2e-5, 3e-5, 5e-5 |  |
| LoRA-qv, LoRA-all | 1e-4, 3e-4, 5e-4, 1e-3 | r = 8, α = 16 (α/r = 2), LoRA dropout 0.1, B = 0 init; `task_type=SEQ_CLS` so the head is trained |
| BitFit | 1e-4, 5e-4, 1e-3, 3e-3 | Freeze all but bias terms and head |
| Head-only | 1e-4, 5e-4, 1e-3, 5e-3 | Freeze the encoder |

Checked against Hu et al. App. D.1 (Table 9): their LoRA RoBERTa-base runs use LR 4e-4 to 5e-4 (inside our grid), r = 8 with **α = 8**, max length 512, batch 16 (SST-2, MRPC) / 32 (RTE), 30–80 epochs, and MRPC/RTE start from an MNLI checkpoint. Our **α = 16 (α = 2r)** is a deliberate departure, following Biderman et al. §4.7 and Shuttleworth et al. §4 (α = 2r gives fewer intruder dimensions and better generalisation); the paper's Section 2.3 must state it with that reason. If a chosen LR lands on a grid edge, extend the grid one step in that direction and say so in the paper.

### 4.3 Seeds and determinism

1. Training seeds {0, 1, 2} for SST-2 and {0, 1, 2, 3, 4} for MRPC and RTE.
2. Call `transformers.set_seed(seed)` *before* building the model, so the head initialisation is identical across methods for a given seed (this is what makes the design paired).
3. Set `torch.backends.cudnn.deterministic = True`, `benchmark = False`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Accept that fp16 kernels are not bit-exact; report it.
4. Seed 0 is used for tuning *and* reported, as is standard; flag it as a minor optimistic bias in the limitations.

### 4.4 Why this stage exists

The most common flaw in LoRA-vs-FT comparisons is unequal tuning: LoRA needs a learning rate roughly an order of magnitude higher than FT, so a shared LR quietly cripples one method. Equal grid sizes, dev-only selection and paired seeds remove three confounds at once.

## Stage 5 — Measurement protocol

Efficiency is measured in **dedicated profiling runs** with fixed-shape batches, separate from the accuracy runs, because real training batches vary in length and would add noise to time and memory. Accuracy comes from the main runs; efficiency from profiling; the paper says so explicitly.

### 5.1 Task metrics (main runs)

1. Accuracy for all tasks; F1 for MRPC; macro-F1 for SST-2.
2. Save per-example test predictions and logits for every run (`preds/{task}_{method}_{seed}.npy`). They feed McNemar tests, error analysis and calibration later at no extra GPU cost.
3. Log dev curves (metric vs step) for convergence-speed comparison.

### 5.2 Efficiency metrics and exact method

| Metric | How it is measured | Configurations |
| --- | --- | --- |
| Trainable / total params | `sum(p.numel() for p in model.parameters() if p.requires_grad)`; report with and without head | All methods |
| Peak training memory | `torch.cuda.reset_peak_memory_stats()` before step 1, then `max_memory_allocated()` and `max_memory_reserved()` after 300 steps | Batch {8, 16, 32, 64} × length {128, 256}; OOM is recorded as a result, not dropped |
| Memory decomposition | `torch.cuda.memory_allocated()` at four points: after model load (weights), after first forward (+ activations), after first backward (+ grads), after first optimizer step (+ Adam states) | Batch 32, length 128, all methods |
| Step time | Inputs padded to max length; `torch.cuda.synchronize()` then `time.perf_counter()` around each optimizer step; drop first 20 steps; report median and IQR over 200 steps | Same grid as memory |
| Phase breakdown (optional) | `torch.cuda.Event` timings for forward, backward, optimizer step | Batch 32, length 128 |
| Throughput | Batch size / median step time (samples/s) | Same grid |
| Time to best checkpoint | Wall-clock from main runs (noisy; reported as secondary) | Main runs |
| Checkpoint size | Bytes of `save_pretrained` output (`model.safetensors` vs `adapter_model.safetensors` + head) | All methods |
| Inference latency | 10 warm-up + 100 timed forwards; batch {1, 32}, length 128 | FT, LoRA unmerged (`PeftModel`), LoRA merged (`merge_and_unload()`) |
| Merge correctness | Max absolute logit difference, merged vs unmerged, on the test set | LoRA-qv, LoRA-all |
| Energy (optional) | `pynvml` power draw sampled at 10 Hz, integrated over the profiling run | Batch 32, length 128 |

Repeat every profiling configuration 3 times in one session, back to back, and report the median, to absorb thermal and scheduling noise on shared cloud GPUs.

### 5.3 Theoretical compute to compare against measurements

With P parameters and T tokens, FT costs about 2PT FLOPs forward and 4PT backward (activation gradients plus weight gradients). LoRA still needs the activation gradients but skips most weight gradients:

```latex
\frac{C_{\text{LoRA}}}{C_{\text{FT}}} \approx \frac{2PT + 2PT}{2PT + 4PT} = \frac{2}{3}
```

So the *ceiling* on LoRA's per-step compute saving is about one third. This prediction is checked against measured step time in Stage 7.3, and it explains why H4 expects a modest speed-up.

### 5.4 Run record (one JSON per run)

Every run writes: config hash, method, task, seed, chosen LR, all metrics, GPU name, driver, CUDA, and versions of `torch`, `transformers`, `peft`, `datasets`, plus the dataset revision hash. A single `collect.py` turns these into every table and figure, so no number in the paper is typed by hand.

### 5.5 Why this stage exists

The rubric asks for computational efficiency metrics alongside task metrics. Measured, decomposed efficiency is also where our paper can say something the parameter-count literature does not: *which* part of the memory and time LoRA actually saves.

## Stage 6 — Ablations

Four required ablations and two optional ones each isolate one design variable of LoRA and map to one hypothesis. Rank and module ablations run on MRPC and RTE (cheap, and where differences are most visible); the data-size ablation runs on SST-2 (the only task large enough to subsample).

| ID | Variable | Levels | Held fixed | Task × seeds | New runs | Tests |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | LoRA rank r | 1, 2, 4, 8, 16, 64 | Wq+Wv, α/r = 2, LR = LoRA-qv's chosen LR | MRPC, RTE × 3 | 30 (r=8 reused) | H5 saturation |
| A2 | Target modules at a matched budget (\~0.28–0.30M adapter params) | Wq r=16; Wv r=16; Wq+Wv r=8; Wq+Wk+Wv+Wo r=4; FFN-only r=3 | Same budget, α/r = 2 | MRPC, RTE × 3 | 24 | H10: direct test of Schulman et al.'s finding that attention-only LoRA trails MLP-only |
| A3 | Training-set size | 500, 2k, 8k, 32k, full (\~65k), nested stratified subsets | Steps = max(3 epochs, 1,000 steps) | SST-2 × 3; FT, LoRA-qv, BitFit | 36 | H7 |
| A4 | Learning rate | The 4-value grids from Stage 4 | Everything else | All tasks, seed 0 (already run in tuning) | 0 (optional +16 for 2 extra seeds on MRPC) | Fairness evidence; LoRA's optimal LR ≈ 10× FT |
| A5 (opt.) | Scaling factor rule | α/r vs α/√r (`use_rslora=True`) at r = 4, 64 | Wq+Wv | MRPC × 3 | 6 | Whether A1 conclusions depend on the scaling choice |
| A6 (opt.) | Model scale | roberta-base vs roberta-large | FT vs LoRA-qv, LR tuned over 3 values | MRPC, RTE × 3 | \~24 | Does the gap shrink with scale? |

### 6.1 Protocol details per ablation

- **A1 rank.** Hold α/r = 2 so the update's scale is constant across ranks; otherwise a rank change also changes the effective learning rate. Save every adapter's A and B matrices: r = 8 and r = 64 feed the subspace analysis in Stage 7.4.
- **A2 modules.** Budgets are computed in code and printed, not assumed. FFN-only at r = 3 gives 12 × 3 × (768 + 3072) × 2 = 276,480 params, close to Wq+Wv r=8 (294,912). Report the exact count in the table.
- **A3 data size.** Subsets are nested (500 ⊂ 2k ⊂ …), drawn once with `split_seed`, so curves differ only by data amount. Small subsets get at least 1,000 steps so they are not under-trained.
- **A4 LR.** Plot dev accuracy vs LR for every method on one panel per task, log-scale x-axis. The horizontal gap between FT's and LoRA's peaks is itself a reportable finding.

### 6.2 Why these and not others

A1 and A2 replicate the two ablations Hu et al. use to argue the low-rank hypothesis (their Tables 5–6), so our results can confirm or contradict them directly. A3 is the cheapest way to test the capacity argument from recent work. Dropout, warmup and weight-decay ablations are skipped: none bears on the research question.

## Stage 7 — Analysis frameworks

Six analyses turn raw numbers into the paper's argument: statistics decide the verdict, the Pareto view shows the trade-off, the memory model explains the savings, spectral analysis explains *how* LoRA matches FT, probes test what accuracy hides, and failure analysis shows where it breaks. All but the profiling run on CPU from saved predictions and weights.

### 7.1 Statistical analysis (decides H1, H2)

1. Report mean ± std and the 95% t-interval for every method × task.
2. Compute paired differences d\_s = Acc\_LoRA(s) − Acc\_FT(s) per seed s; run paired TOST with the Stage 2 margins; assign one of the four verdicts.
3. Sensitivity check: Welch's t-test (unpaired) on the same data; report if the verdict changes.
4. H2 variance claim: Levene's test, LoRA vs FT, on RTE seed scores.
5. Per-example agreement: McNemar's test on each seed's test predictions (do the methods make *different* errors, not just different counts?).
6. Holm correction across the three task-level comparisons.
7. State plainly that n = 3–5 seeds gives low power, and report CI widths so a reader can see it.

### 7.2 Accuracy–efficiency trade-off (headline figure)

Two panels: accuracy (mean ± std) against trainable parameters (log x-axis) and against measured peak memory. Every method and every A1 rank is one point; the Pareto front is drawn. Report "gap recovered" (Stage 3.5) per method and task.

### 7.3 Memory and time model (decides H3, H4)

With P total and Pₜ trainable parameters, mixed precision with fp32 master weights, and Adam:

```latex
M_{\text{FT}} \approx \underbrace{4P}_{\text{weights}} + \underbrace{4P}_{\text{grads}} + \underbrace{8P}_{\text{Adam } m,v} + A(b,L) \qquad M_{\text{LoRA}} \approx 4P + 16P_t + A'(b,L)
```

For RoBERTa-base, 16P ≈ 2.0 GB vs 4P ≈ 0.5 GB, so LoRA saves at most \~1.5 GB of state; activations A grow with batch b and length L. Protocol:

1. Fit A(b, L) as linear in b·L from the FT profiling grid.
2. Plot predicted vs measured peak memory for every configuration; report residuals.
3. Show the saving percentage falling as b·L rises (the core H3 figure).
4. Compare measured step-time saving with the 2/3 compute ceiling from Stage 5.3; if lower, use the phase breakdown to say where time goes (kernel launch overhead of small LoRA matmuls is the usual suspect at this model size).
5. One clearly labelled extrapolation line: what the same formula predicts for a 7B model (16P ≈ 112 GB vs 4P ≈ 28 GB), to explain why LoRA matters more at scale. Mark it as a calculation, not a measurement.

### 7.4 Spectral analysis of the updates (decides H6)

All on saved weights, per layer, for Wq and Wv; 768×768 SVDs run in seconds on CPU.

- **Effective rank of the FT update.** ΔW = W\_FT − W₀; report stable rank ‖ΔW‖²\_F / ‖ΔW‖²₂, the rank needed for 90% of spectral energy, and the energy captured by the top 8 directions. This tests the low-rank hypothesis directly instead of assuming it.
- **Subspace similarity (Hu et al. §7).** Grassmann similarity between the r = 8 and r = 64 adapters:

```latex
\phi(A_{r=8}, A_{r=64}, i, j) = \frac{\lVert U_{A_{r=8}}^{i\,\top} U_{A_{r=64}}^{j} \rVert_F^2}{\min(i, j)}
```

- **Intruder dimensions (Shuttleworth et al., Algorithm 1).** For the top k = 10 singular vectors of each tuned matrix, find the maximum cosine similarity to any singular vector of W₀; count those below ε, sweeping ε ∈ {0.3, 0.5, 0.7}. Compare FT, LoRA r = 8 and LoRA r = 64.

### 7.5 What accuracy hides (optional probes, inference only)

- **Out-of-distribution transfer:** evaluate SST-2 models on 2,000 IMDB test reviews (truncated to 256 tokens), FT vs LoRA.
- **Forgetting:** masked-language-model loss on a WikiText-103 validation sample, using the original pretrained LM head on top of each fine-tuned encoder (LoRA merged). Lower drift = "forgets less" (Biderman et al.).

### 7.6 Failure-case analysis

1. **Seed collapse:** count runs within 2 points of the majority-class baseline on RTE and MRPC, per method; plot every seed as a dot (strip plot).
2. **Disagreement set:** examples FT gets right and LoRA wrong, and vice versa; read 15 of each; tag by negation, sarcasm, length, lexical overlap (MRPC/RTE).
3. **Accuracy by input-length quartile** for FT vs LoRA.
4. **Convergence:** steps to reach 99% of final dev accuracy.
5. **Efficiency anomalies:** cases where LoRA is *not* cheaper (small batch, unmerged inference) are reported as findings, not hidden.

### 7.8 Rank-r truncation of the full fine-tuning update ("oracle" analysis, decides H8)

This analysis asks whether a good rank-r solution *exists* (by cutting full fine-tuning's own update down to rank r) and compares that with whether LoRA *finds* one by training. Together they separate a capacity limit from an optimisation limit. It needs no new training, only SVDs and evaluation of saved weights.

1. Save the selected checkpoint of every full fine-tuning main run in fp16: 3 + 5 + 5 = 13 checkpoints, \~250 MB each, \~3.3 GB in total.
2. For each of the 72 encoder linear matrices (12 layers × Wq, Wk, Wv, Wo, FFN-in, FFN-out), compute ΔW = W\_FT − W₀ and its SVD, and keep the best rank-r approximation ΔW\_r = U\_r Σ\_r V\_rᵀ (Eckart–Young).
3. Build two oracle models for r ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256} plus untruncated:
   - **Oracle-all:** W₀ + ΔW\_r in all 72 matrices; embeddings, biases, LayerNorms and head taken from the full fine-tuning run. Shows how low-rank the full fine-tuning solution is *as a function*, not only as a spectrum.
   - **Oracle-qv:** W₀ + ΔW\_r in Wq and Wv only, everything else pretrained, head re-fitted. This lives in the same parameter space as LoRA-qv at the same r. To re-fit the head cheaply, cache the encoder's \[CLS\] features once per (rank, seed) and train the head on CPU in seconds.
4. Evaluate on test (analysis only, never used for selection); report mean ± std over seeds.
5. Draw the oracle curves on the same axes as the A1 rank curve (LoRA-qv vs r), with full fine-tuning as a shaded band.

**How to read the result at a given rank r:**

|  | LoRA-qv(r) ≈ full FT | LoRA-qv(r) < full FT |
| --- | --- | --- |
| **Oracle(r) ≈ full FT** | A low-rank solution exists and LoRA finds it | **Optimisation gap:** the solution exists, LoRA's training doesn't reach it |
| **Oracle(r) < full FT** | **Different solution:** full FT's update isn't low-rank, but LoRA finds another low-rank one (links to intruder dimensions, 7.4) | **Capacity gap:** rank r is too small for this task |

**Caveats to state in the paper.** Per-matrix truncation is greedy, not jointly optimal for the loss, so the oracle is a lower bound on what rank r can do. Oracle-qv discards everything full FT changed outside Wq and Wv, so a low score there can mean "the full FT solution was spread out", not "no qv solution exists". Delta-compression papers truncate fine-tuning updates in similar ways; cite them and frame this as applying the idea to the LoRA-vs-full question.

### 7.9 Cost to reach a target accuracy (decides H9)

Per-step savings (Stage 5) ignore that LoRA may need more steps. This analysis prices the whole run: how much compute each method spends to *reach* a given dev accuracy.

1. **Finer dev evaluation in the main runs:** every 200 steps on SST-2, every half epoch on MRPC and RTE (adds roughly 5–10% to run time).
2. **At each evaluation point log:** optimizer steps, cumulative training-only time (a callback that excludes evaluation time), non-padding tokens processed, and estimated FLOPs from the Stage 5.3 formula.
3. **Targets:** a common target per task = 99% of full fine-tuning's mean best dev accuracy (97% as a secondary). Also report each method reaching 99% of its *own* best.
4. **Three cost measures:** (a) steps; (b) raw GPU-seconds, valid only when all runs of a task ran on the same GPU type; (c) **normalised GPU-seconds** = steps × the profiled median step time on the reference GPU. Measure (c) is primary, because it stays comparable even if runs are spread across machines.
5. **Runs that never reach the target** are reported as "not reached (k of n seeds)", never dropped.
6. **Figure:** fraction of seeds that have reached the target vs normalised GPU-seconds, one curve per method, one panel per task.
7. **Headline number:** time-to-target saving vs per-step saving. If the first is much smaller, the paper's efficiency claim must be the smaller one.

### 7.7 Synthesis framework

The discussion ends in one table: rows = conditions (data size, rank, modules, model scale), columns = accuracy verdict, memory saving, time saving, storage saving. It answers the research question as "yes, under these conditions; no, under these", which is the form graders reward for critical synthesis.

## Stage 8 — Register of tables and figures

The paper carries 6 tables and 8 figures in the body (the sample has 2 tables and 7 figures), with overflow in an appendix. Every exhibit is generated by `collect.py` from run JSONs. Each one below states the single point it must make.

### 8.1 Tables

| ID | Content | Point it makes | Section | Mirrors in sample |
| --- | --- | --- | --- | --- |
| T1 | Dataset statistics: train/dev/test sizes, metric, max length | Data regimes span 25× in size | 2 | — |
| T2 | Hyperparameters: shared + per-method LR grids and chosen LRs | Tuning was equal and transparent | 2 (or appendix) | Setting paragraph, §5.1 |
| T3 | **Main results.** Column groups "Task performance" (SST-2 Acc, MRPC Acc/F1, RTE Acc, each mean ± std) and "Efficiency" (trainable %, peak memory GB, step time ms, checkpoint MB), ↑/↓ on every column, best in bold. Rows: Hu et al. (reported) reference row, Head-only, BitFit, Full FT, LoRA-qv, LoRA-all | The answer to the RQ in one glance | 3 | Table 1, incl. the "Ideal" row |
| T4 | Equivalence results per task: d, 90% CI, δ, verdict, McNemar p (Holm-adjusted) | "Comparable" is decided by a test, not by eye | 3 | — (goes beyond sample) |
| T5 | Ablations as sub-tables: (a) rank r = 1…64, (b) target modules at a matched budget, with exact param counts | Low rank and spread across modules suffice | 3 | Table 2 (a)/(b) |
| T6 | Synthesis: conditions × verdicts (accuracy, memory, time, storage) | When LoRA is and isn't comparable | 3 end / 4 | — |
| T-A1 (appendix) | Full profiling grid: method × batch × length → memory, step time, OOM; inference latency merged vs unmerged | Full evidence behind Fig. 4 | Appendix | — |

### 8.2 Figures

| ID | Content | Point it makes | Section | Mirrors in sample |
| --- | --- | --- | --- | --- |
| F1 | Schematic: frozen W₀ beside trainable A (r×k) and B (d×r), plus the merge for inference | What LoRA changes and what it does not | 1 | Fig. 1/2 overview |
| F2 | Pipeline: 3 tasks × 5 methods × seeds → main runs; profiling runs; saved weights → analyses | The study is controlled and reproducible | 2 | Fig. 2 framework |
| F3 | Two-panel Pareto: accuracy vs trainable params (log), accuracy vs peak memory; A1 ranks as extra points | LoRA sits on the efficiency frontier | 3 (headline) | — |
| F4 | (a) Stacked bars of memory parts (weights, activations, grads, Adam) per method; (b) memory saving % vs batch × length, measured dots and model line | Savings come from optimizer state and shrink as activations grow | 3 | — |
| F5 | Accuracy vs rank (log x), MRPC and RTE, FT mean ± std as a shaded band | Saturation by r ≈ 4–8 | 3 | Fig. 6a budget curve |
| F6 | Accuracy vs training-set size (log x), FT vs LoRA vs BitFit with error bars | Where the gap opens or closes | 3 | Fig. 6b training curves |
| F7 | (a) Normalised singular-value spectrum of ΔW, FT vs LoRA; (b) φ heatmap r=8 vs r=64; (c) intruder-dimension counts vs ε | Same accuracy, different solutions | 3 | — |
| F8 | Failure cases: RTE strip plot of every seed per method, plus 3–4 disagreement examples in a small inset table | Where and how LoRA or FT breaks | 4 (limitations) | Fig. 7 failure cases |
| F-A1 (appendix) | Dev accuracy vs learning rate for every method | Equal tuning; LoRA's optimum sits \~10× higher | Appendix | — |

### 8.3 Conventions for every exhibit

- Caption opens with a bold phrase, then 1–3 sentences on what to notice (sample style).
- Same colour per method across all figures; FT always the reference style (black or grey).
- Error bars = std over seeds; say so in every caption.
- Vector output (PDF/SVG) at the template's column width; no titles inside plots (the caption is the title).

## Stage 9 — Section-by-section writing plan

The paper targets \~5,000 words of body text (about 11–12 LNCS pages with exhibits) plus a 170-word abstract and an appendix of any length, split \~23 / 28 / 42 / 7 across the four required sections. That is shorter than the sample on purpose: readers of a portfolio paper skim, and the two added analyses replace weaker material rather than adding pages. Write in this order: Methodology (during runs) → Results → Background → Introduction → Conclusion → Abstract.

| Subsection | Words | What it says | Exhibits |
| --- | --- | --- | --- |
| **Abstract** | 170 | Context, gap, setup, three headline numbers (accuracy verdict, memory saving, time-to-target saving), the oracle finding in one clause | — |
| **1 Introduction and Background** | **1,150** |  |  |
| 1.1 Introduction | 500 | Fine-tuning cost → PEFT promise → conditional evidence and per-step / parameter-count efficiency claims → our controlled study → contributions (1)–(3) → headline result | — |
| 1.2 Parameter-efficient fine-tuning and LoRA | 400 | PEFT families in one paragraph; low-rank hypothesis, Eq. 1, init, parameter count, merge, why savings are partial | F1 |
| 1.3 Evidence on LoRA vs full fine-tuning | 250 | Hu; Biderman; Shuttleworth; Schulman et al. 2025; the gap our study fills | — |
| **2 Research Question and Methodology** | **1,400** | Opens with a roadmap paragraph |  |
| 2.1 Research question and hypotheses | 350 | RQ, δ margins, TOST (Eq.), four verdicts, H1–H9 as a compact list | — |
| 2.2 Models, data and methods | 400 | RoBERTa-base; three tasks and the dev/test protocol; M1–M5 with parameter counts incl./excl. head | T1 |
| 2.3 Training and tuning protocol | 250 | Shared settings, equal LR grids, paired seeds, checkpoint rule (full table in appendix) | — |
| 2.4 Efficiency measurement | 250 | Profiling runs, memory model (Eq.), 2/3 compute ceiling, normalised GPU-seconds, hardware | — |
| 2.5 Analysis methods | 150 | Statistics; truncation oracle (Eq. for ΔW\_r); spectral metrics | — |
| **3 Experimental Results and Analysis** | **2,100** | Bold run-in heads; every claim points to an exhibit |  |
| 3.1 Main comparison | 500 | Per task: numbers, verdict, comparison with Hu's reported numbers and why ours differ | T2 (main), T3 (equivalence) |
| 3.2 Efficiency: per step and to target | 500 | Memory measured vs predicted; per-step time vs the 2/3 ceiling; then time-to-target, and which saving the paper actually claims | F2 (Pareto), F3 (memory), F4 (time-to-target) |
| 3.3 Ablations | 350 | Rank saturation, module placement at a fixed budget, data size; LR sensitivity in one line | T4, F5 (rank + oracle curves), F6 (data size) |
| 3.4 Capacity or optimisation? | 500 | Oracle truncation result read through the 2×2 table; spectra and intruder dimensions as supporting evidence | F5 (shared with 3.3), F7 |
| 3.5 Trade-offs and synthesis | 250 | Conditions table; where LoRA lost; practical recommendation | T5 |
| **4 Conclusion and References** | **350** |  |  |
| 4.1 Conclusion | 120 | RQ answered in 2–3 sentences with numbers | — |
| 4.2 Limitations and failure cases | 180 | One backbone family; small test sets; GPU-specific timings; seed 0 used for tuning; greedy oracle; classification only | F8 |
| 4.3 Future work | 50 | Generative LLMs, larger models, DoRA/rsLoRA | — |
| References | — | 15–20 entries, numbered \[n\] | — |
| **Appendix** (not counted) | — | Hyperparameter table, full profiling grid, LR curves, pipeline diagram, per-seed results, all deviations from plan | — |

Body exhibits: 5 tables and 8 figures, numbered here as they will appear in the paper (Stage 8 IDs are working names). Stage 8's register still holds, with these changes: the hyperparameter table and pipeline figure move to the appendix; the time-to-target figure is added; the oracle curves join the rank figure; spectral analysis is cut to two panels (spectrum, intruder counts).

### 9.1 Writing rules for the whole paper

- Past tense for what was done, present tense for what the results show.
- Every number has a unit and an uncertainty (± std or CI).
- Every claim in Sections 3–4 cites a table or figure; every literature claim cites a reference.
- When a result goes against a hypothesis, state it in the first sentence of its paragraph, then explain it (the sample does this for IKG hurting CLIP/FVD).
- Avoid "LoRA is as good as FT" without the verdict word from Stage 2.

### 9.2 Templates for the two hardest paragraphs

- **Verdict paragraph (3.1):** "On \[task\], LoRA-qv reached \[x ± s\]% vs \[y ± s\]% for full FT (d = \[d\], 90% CI \[a, b\]). With δ = \[δ\], the two are \[verdict\] (Table 4). \[One sentence comparing to Hu et al.’s reported numbers.\] \[One sentence on variance or McNemar.\]"
- **Efficiency paragraph (3.2):** "LoRA trained \[p\]% of the parameters but cut peak memory by only \[m\]% at batch \[b\], length \[L\]. Fig. 4a shows why: \[component\] accounts for \[q\]% of FT’s memory, and LoRA removes \[only that part\]. As b × L grows, the saving falls to \[m′\]% (Fig. 4b), matching the model within \[e\]%."

## Stage 10 — Execution: schedule, compute budget, reproducibility, risks

The core study, including the oracle and time-to-target analyses, is about 200 training runs and \~27 T4 GPU-hours. That fits in one to two weeks of Kaggle's free quota with no spending; renting is a fallback costing under $10. Every estimate is a guess until the Phase 0 pilot measures real step times.

### 10.0 Where each part runs

| Machine | Use it for | Don't use it for |
| --- | --- | --- |
| **Kaggle (free; reference GPU)** — 2× T4, \~30 GPU-hours/week, 12-hour sessions | All training runs and **all** efficiency profiling. Run two jobs at once, one per T4 (`CUDA_VISIBLE_DEVICES=0` / `1`): quota counts session time, so this roughly doubles work per quota hour | Leaving sessions idle (idle time still burns quota) |
| **Laptop** | SVDs, oracle construction, head re-fits on cached features, statistics, figures, writing. Small-task training only if it has an NVIDIA GPU with ≥ 8 GB | Any timing or memory measurement that goes in the paper (different GPU, thermal throttling) |
| **Colab free** | Overflow runs when Kaggle quota is spent | Profiling (GPU type not guaranteed) |
| **Rented GPU (fallback)** — e.g. RTX 3090/4090 community cloud, roughly $0.2–0.4/hour | Catching up if behind: move a whole block (e.g. all of A3) there, never split one task's main runs across GPU types | Profiling, unless you re-run *all* profiling on it |

Rule that keeps the efficiency claims valid: one reference GPU (Kaggle T4) for every number about memory and time. Time-to-target uses normalised GPU-seconds (steps × profiled step time on the reference GPU), so accuracy runs can live anywhere without breaking it.

### 10.1 Run count and GPU-hour estimate

| Block | Runs | Est. minutes per run (T4) | Est. GPU-hours |
| --- | --- | --- | --- |
| LR tuning, SST-2 (1 epoch per trial) | 20 | \~4 | \~1.5 |
| LR tuning, MRPC + RTE | 40 | \~7 | \~4.5 |
| Main seeds, SST-2 (seeds 1–2) | 10 | \~12 | \~2 |
| Main seeds, MRPC + RTE (seeds 1–4) | 40 | \~7 | \~4.5 |
| Extra dev evaluations for time-to-target (7.9) | — | +5–10% on main runs | \~1 |
| A1 rank | 30 | \~7 | \~3.5 |
| A2 modules | 24 | \~7 | \~3 |
| A3 data size | 36 | 1–6 | \~2 |
| Profiling grid (300-step runs, 3 repeats) | \~120 short | \~0.5 | \~1.5 |
| Oracle (7.8): feature caching for head re-fits + test evaluations | \~200 evaluation passes | seconds–1 | \~1 (or laptop CPU, slower) |
| Spectral, statistics, figures | CPU | — | 0 |
| **Core total** | **\~200 training runs** |  | **\~25–27** |
| Optional A5, A6, LLM track | — | — | +6 to +15 |

Storage: 13 full fine-tuning checkpoints in fp16 (\~3.3 GB) for the oracle and spectral analyses fit within Kaggle's 20 GB working space; copy them to a Kaggle dataset or your laptop as they finish.

**Pruning order if behind schedule** (cut from the top, never touch the main comparison): stretch track → A6 → A5 → extra A4 seeds → A1 ranks down to {1, 4, 8, 64} → MRPC/RTE epoch budget 20 → 10 for all methods → RTE/MRPC seeds 5 → 3 (widens CIs; say so).

### 10.2 Phases (two tracks run in parallel)

| Phase | Days (relative) | GPU track | Writing/analysis track | Gate to pass before moving on |
| --- | --- | --- | --- | --- |
| 0 Pilot | 1–2 | One run of every method on RTE, seed 0, mid-grid LR; one profiling config | Repo skeleton, run JSON schema, `collect.py` stub | All 5 methods train without errors; FT and LoRA dev accuracy clearly above the RTE majority baseline; memory decomposition sums correctly; step times recorded → re-estimate 10.1 |
| 1 Tuning | 3–5 | LR sweeps, all tasks | Citation ledger (Stage 1.4); draft Section 2 | No chosen LR on a grid edge (else extend) |
| 2 Main + profiling | 5–9 | Remaining seeds; full profiling grid | Tables T3/T4 and Fig. F3/F4 generated from real JSONs | All main cells filled; verdicts computed |
| 3 Ablations + mechanism | 9–13 | A1–A3 (+ options) | Spectral analysis, probes, failure analysis on CPU | **Stretch decision:** start the decoder track only if Phases 0–2 finished on time |
| 4 Writing | 13–17 | Re-runs only for bugs | Sections 3 → 1 → 4 → abstract | Every claim cites an exhibit |
| 5 Verification | 17–19 | One config re-run in a fresh environment | Regenerate all exhibits from scratch; check every number in the text against JSON; cold read by someone else (or a fresh Claude session) against the rubric | Re-run matches within the reported std; no orphan numbers |

### 10.3 Reproducibility checklist

- [ ] Public repo: `configs/` (one YAML per run family), `src/train.py`, `src/profile.py`, `src/analysis/`, `splits/`, `results/` (run JSONs), `collect.py`, `README.md` with exact commands
- [ ] `requirements.txt` with pinned versions; environment dump saved in every run JSON
- [ ] Dataset revision hash and split index files committed
- [ ] Skip-if-done logic keyed on config hash, so Kaggle's session time limit never loses finished runs
- [ ] LoRA adapters (a few MB each) released; FT checkpoints kept privately for the spectral analysis
- [ ] Seeds, LR choices and every deviation from this plan listed in an appendix

### 10.4 Risks and planned responses

| Risk | Likelihood | Response decided now |
| --- | --- | --- |
| FT collapses on some RTE seeds | High | Report every seed; never re-run selectively; it is evidence for H2 |
| LoRA underperforms Hu's reported numbers | Medium | Expected partly (dev-only selection, fewer epochs, pretrained not MNLI init — confirmed: Hu App. D.1 starts MRPC, RTE and STS-B LoRA from their best MNLI checkpoint); explain, don't tune on test |
| Verdicts come out "inconclusive" | Medium | Pre-declared category; report CI widths and the seeds needed for a decision (power analysis) |
| fp16 overflow at high LoRA LR | Low–medium | GradScaler is on; log NaN runs; treat as a grid-edge failure |
| Timing noise on shared cloud GPUs | Medium | Fixed shapes, warm-up discard, 3 repeats, medians, same session |
| Compute overrun | Medium | Pruning order in 10.1 |
| Session timeouts | High on Kaggle | Per-run checkpoints and skip-if-done |

## Open decisions to confirm before running

Six inputs would change the plan; each has a default so work can start now.

| Decision | Default if unanswered | What changes if different |
| --- | --- | --- |
| Page or word limit and template | Decided: no external limit. Target \~5,000 words of body (\~11–12 LNCS pages), shorter than the sample, plus an appendix of any length | Word budgets in Stage 9 scale proportionally; appendix absorbs overflow |
| Deadline | \~3 weeks from start (Stage 10 phases) | Shorter: apply the pruning order early; longer: run A5, A6 |
| GPU access | Free Kaggle/Colab T4 | A university or local GPU with ≥ 24 GB allows roberta-large and the decoder track in the core |
| Does the course expect an LLM (decoder) experiment? | No; encoder classification is enough | Promote the stretch track (Qwen2.5-0.5B, LoRA vs FT, plus QLoRA) to core and cut A3 |
| Equivalence margins δ = 1.0 / 2.0 | Keep | Must be fixed before Phase 1; changing later invalidates the test |
| Citation style | Numbered \[n\], as in the sample | Only formatting |

## Reference set

Eighteen references cover every claim the plan makes; the first six are required reading before Phase 1. Links point to arXiv or the original post; confirm final venue details when formatting the bibliography.

**Required reading**

1. Hu et al. 2021 — [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (ICLR 2022). Core method, RoBERTa GLUE numbers, rank/module ablations, subspace similarity.
2. Aghajanyan et al. 2021 — [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255). The low-rank motivation.
3. Biderman et al. 2024 — [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) (TMLR). Conditional gap; FT updates have 10–100× higher rank.
4. Shuttleworth et al. 2024 — [LoRA vs Full Fine-tuning: An Illusion of Equivalence](https://arxiv.org/abs/2410.21228) (NeurIPS 2025). Intruder dimensions; includes RoBERTa.
5. Schulman and Thinking Machines Lab 2025 — [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/). LoRA matches FT for small-to-medium SFT, lags beyond its capacity; all-layer LoRA.
6. Ben Zaken et al. 2022 — [BitFit](https://arxiv.org/abs/2106.10199). Our competing PEFT baseline.

**Background and variants**

7. Liu et al. 2019 — [RoBERTa](https://arxiv.org/abs/1907.11692).
8. Wang et al. 2018 — [GLUE](https://arxiv.org/abs/1804.07461).
9. Houlsby et al. 2019 — [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751) (adapters).
10. Li and Liang 2021 — [Prefix-Tuning](https://arxiv.org/abs/2101.00190).
11. Lester et al. 2021 — [The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/abs/2104.08691).
12. He et al. 2022 — [Towards a Unified View of Parameter-Efficient Transfer Learning](https://arxiv.org/abs/2110.04366).
13. Li et al. 2018 — [Measuring the Intrinsic Dimension of Objective Landscapes](https://arxiv.org/abs/1804.08838).
14. Dettmers et al. 2023 — [QLoRA](https://arxiv.org/abs/2305.14314).
15. Zhang et al. 2023 — [AdaLoRA](https://arxiv.org/abs/2303.10512).
16. Liu et al. 2024 — [DoRA](https://arxiv.org/abs/2402.09353).
17. Kalajdzievski 2023 — [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA (rsLoRA)](https://arxiv.org/abs/2312.03732).

**Tools and statistics**

18. Mangrulkar et al. 2022 — [PEFT library](https://github.com/huggingface/peft); Schuirmann 1987, two one-sided tests procedure for equivalence (cite from a statistics text).

Structural benchmark: Li et al. 2026, *HAT-4D* (arXiv 2606.28215), the sample paper provided.
