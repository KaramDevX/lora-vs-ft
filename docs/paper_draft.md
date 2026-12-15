# LoRA vs. Full Fine-Tuning: Comparable Accuracy, Bounded Savings

*A controlled study of accuracy, memory and compute with RoBERTa-base on GLUE*

**Research Paper**

Research question C4: Can LoRA achieve performance comparable to full fine-tuning while reducing computational requirements?

**Karam Hamad**

Neptun code: JITJ8M

Artificial Intelligence — Project Work

University of Szeged

December 2026

---

**Abstract.** Low-rank adaptation (LoRA) is widely reported to match full fine-tuning (FT) at a fraction of the cost, usually on the evidence of trainable-parameter counts and single runs. We test this claim with RoBERTa-base on three GLUE tasks (SST-2, MRPC and RTE). We compare FT, two LoRA configurations, BitFit and a head-only baseline under equal tuning budgets, three paired seeds and a pre-declared equivalence test, with costs measured on one GPU. LoRA is within one point of FT on every task and statistically equivalent to it on SST-2. On the two small tasks, three seeds cannot decide. Attention-only LoRA needs 40–50% less training memory, and its checkpoints are 140 times smaller. Its per-step compute saving (34–36%), however, is capped by a two-thirds analytical bound, and it reached 99% of FT's accuracy in only two of nine runs. A rank-8 truncation of FT's own update keeps 98–101% of FT's accuracy, so LoRA's shortfall is not a lack of rank.

## 1 Introduction and Background

### 1.1 Introduction

Adapting a pretrained transformer to a downstream task usually means full fine-tuning (FT). Every weight is updated, each task needs its own copy of the model, and training must hold gradients and optimizer state for all parameters. Parameter-efficient fine-tuning (PEFT) trains a small set of parameters instead. LoRA \[1\], which learns a low-rank update beside each frozen weight matrix, has become the default choice. Hu et al. report that it matches or exceeds FT with RoBERTa \[2\] on the GLUE benchmark \[3\] while training a fraction of a percent of the parameters.

That claim is harder to use than it looks, for two reasons. First, later evidence is conditional. LoRA can learn less than FT on large, hard datasets \[4\], can reach equal accuracy through structurally different solutions \[5\], and depends on where it is applied and how it is tuned \[6\]. Second, efficiency is usually reported as trainable-parameter counts, which say little about the memory a GPU must hold or the compute needed to reach a given accuracy.

We therefore ask: **can LoRA achieve performance comparable to full fine-tuning while reducing computational requirements?** We answer in a small, fully controlled setting. RoBERTa-base is fine-tuned on three GLUE tasks with five methods, equal tuning budgets and paired seeds. "Comparable" is decided by a pre-declared equivalence margin, and costs are measured directly rather than inferred. Beyond the main comparison, we truncate FT's own update to low rank, to ask whether LoRA's gap is one of capacity or of optimisation.

### 1.2 LoRA and other parameter-efficient methods

FT makes every weight trainable:

```latex
W = W_0 + \Delta W, \qquad \Delta W \in \mathbb{R}^{d \times k} \text{ fully trainable.} \tag{1}
```

With Adam in mixed precision, each trainable parameter costs about 16 bytes (fp32 weights, gradients and two moment estimates). That is roughly 2 GB for a 125M-parameter model before any activations are stored. PEFT methods avoid this cost in different ways. BitFit \[7\] trains only the bias terms, about 0.08% of the parameters, and serves as our selective-tuning baseline. Adapters \[8\] insert small bottleneck layers, which adds inference latency, and prefix tuning \[9\] learns continuous vectors that occupy sequence positions.

LoRA builds on the finding that fine-tuning has a low intrinsic dimension \[10\], and hypothesises that the weight update itself has low rank:

```latex
h = W_0 x + \frac{\alpha}{r} B A x, \quad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d,k), \quad A \sim \mathcal{N}(0, \sigma^2),\; B = 0. \tag{2}
```

Because B starts at zero, training starts from the pretrained function. With r = 8 on Wq and Wv in all 12 layers, LoRA trains 2 × 12 × 8 × (768 + 768) = 294,912 parameters, 0.24% of the model. After training, the product is merged into the frozen weight, so the deployed model keeps its original shape and latency (Fig. 1):

```latex
W = W_0 + \frac{\alpha}{r} B A. \tag{3}
```

The saving is only partial. Gradients must still flow through the frozen W₀ to reach earlier layers, so the forward pass, the stored activations and the activation gradients cost the same as in FT. Only the weight gradients and the optimizer state for W₀ disappear. Section 3.2 measures what this means in practice.

*Diagram: LoRA trains two small factors beside a frozen weight, then merges them (Fig. 1 · LoRA training and merge)*

**Fig. 1. LoRA reparameterisation and merge.** During training (left), W₀ is frozen and only A and B receive gradients. For inference (right), (α/r)BA is folded into W₀, so the deployed layer keeps its shape and adds no latency.

### 1.3 Evidence on LoRA vs full fine-tuning

Hu et al. \[1\] report LoRA matching or exceeding FT on GLUE with RoBERTa and DeBERTa. Their MRPC and RTE LoRA runs, however, start from an MNLI-adapted checkpoint, so the RTE comparison with FT is not like-for-like. On Llama-2-7B for code and mathematics, Biderman et al. \[4\] find that LoRA underperforms FT but forgets less, while FT learns updates of 10–100× higher rank. Shuttleworth et al. \[5\] show that equal accuracy can hide different solutions: LoRA introduces high-ranking "intruder dimensions" that FT does not. Schulman et al. \[6\] find that LoRA matches FT on small and medium datasets when applied to all layers with a roughly 10× higher learning rate, and that attention-only LoRA trails MLP-only LoRA. Variants such as rsLoRA \[11\] and DoRA \[12\] change LoRA's scaling or parameterisation. Most of this evidence comes from 7B-scale models and single runs. We ask whether the same conditions appear in a small, controlled setting with measured costs, several seeds and an equivalence test.

## 2 Research Question and Methodology

### 2.1 Evaluation criterion

To make "comparable" testable, we fixed an equivalence margin δ before any run. For each seed s, both methods start from the same classifier-head initialisation and see the same data order. The paired difference dₛ = Acc\_LoRA(s) − Acc\_FT(s) therefore removes most seed noise. LoRA is **equivalent** to FT when the 90% confidence interval of the mean paired difference lies inside \[−δ, +δ\], which is the two one-sided tests procedure (TOST) at α = 0.05 \[13\]:

```latex
\bar d \pm t_{0.95,\,n-1}\, \frac{s_d}{\sqrt{n}} \subset [-\delta, +\delta] \quad \Longleftrightarrow \quad \text{equivalent}. \tag{4}
```

We set δ = 1.0 accuracy point for SST-2 and MRPC and 2.0 for RTE, whose 277-example test set makes one example worth 0.36 points. Each comparison is judged *equivalent*, *non-inferior*, *inferior* or *inconclusive* (interval too wide to decide). Holm correction is applied across the three tasks, and McNemar's test on per-example predictions checks whether the methods make different errors. For each cost metric we report the relative saving against FT. We also pre-declared ten hypotheses (H1–H10), each tied to prior work. Table 9 lists them with their outcomes.

### 2.2 Model, data and methods

**Model and data.** All experiments fine-tune the pretrained `roberta-base` checkpoint (124.6M parameters) \[2\], for which Hu et al. report both LoRA and FT results. We use three GLUE tasks \[3\] whose training sets differ 29-fold (Table 1). GLUE test labels are not public, so the official validation set serves as our test set. A stratified development set, carved once from each training set, is used for all model selection, and test accuracy is read once per run.

**Table 1. Tasks and splits.**

| Task | Type | Train | Dev | Test | Metric |
| --- | --- | --- | --- | --- | --- |
| SST-2 | Sentiment | 65,349 | 2,000 | 872 | Accuracy |
| MRPC | Paraphrase | 3,268 | 400 | 408 | Accuracy, F1 |
| RTE | Entailment | 2,240 | 250 | 277 | Accuracy |

**Methods.** We compare five methods (parameter counts in Table 2). *Full FT* trains everything. *LoRA-qv* applies r = 8 to Wq and Wv, which is Hu et al.'s configuration. *LoRA-all* applies r = 8 to all six linear matrices per layer, as recommended for large language models \[6\]. *BitFit* \[7\] trains only the biases. *Head-only* trains only the classifier and serves as the floor. All methods except FT also train the 592k-parameter classification head. We answer the research question with the better of the two LoRA configurations. To place each method between floor and ceiling, we report the gap it recovers, G = (Acc\_method − Acc\_head)/(Acc\_FT − Acc\_head).

**Ablations.** On MRPC, we vary LoRA-qv's rank, r ∈ {1, 8, 64} (A1), and test feed-forward-only LoRA at a matched budget (r = 3, 276k parameters; A2). On SST-2, we train FT and LoRA-qv on 500 and 4,000 examples (A3). The ablations use one or two seeds per new configuration and are indicative, not tests.

### 2.3 Training and tuning

**Shared settings.** Every method uses AdamW with a linear schedule and 6% warm-up, gradient clipping at 1.0, dropout 0.1, and weight decay 0.01 (none on biases or LayerNorm), in fp16 mixed precision. Batch size is 32 for SST-2 and 16 for MRPC and RTE. Training runs for 1 epoch on SST-2 and 20 on MRPC and RTE, and the checkpoint with the best development accuracy is the one tested. LoRA uses α = 2r, following \[4, 5\], which keeps the update's scale fixed across ranks. The implementation uses PyTorch, Hugging Face Transformers and the PEFT library \[14\]; code and results are public.

**Equal tuning.** LoRA's best learning rate is roughly ten times FT's \[6\], so a shared rate would handicap one method. Each method instead gets its own four-point grid, selected on the development set with seed 0: FT {1, 2, 3, 5}×10⁻⁵; LoRA {1, 3, 5, 10}×10⁻⁴; BitFit {1, 5, 10, 30}×10⁻⁴; head-only {1, 5, 10, 50}×10⁻⁴. This gives 60 tuning runs.

**Seeds.** We run three seeds per method and task, with seed 0 being the tuning run. The seed fixes the classifier head and the data order across methods, and cuBLAS and cuDNN run in deterministic mode.

### 2.4 Efficiency measurement

All runs use one NVIDIA Tesla T4 GPU (15 GB) on Kaggle. Peak memory and time per step come from the training runs. Separate fixed-shape profiling runs (batch 16, 32 and 64, length 128, median of 150 timed steps) split memory into weights, activations, gradients and optimizer state, and split time into forward, backward and optimizer phases. Two simple models set expectations. For memory, with P parameters of which Pₜ are trainable:

```latex
M_{\mathrm{FT}} \approx 16P + A(b, L), \qquad M_{\mathrm{LoRA}} \approx 4P + 16P_t + A'(b, L). \tag{5}
```

LoRA thus removes about 1.5 GB of parameter-related memory, but nothing in the activation term A, which grows with batch size b and length L. For compute, FT's backward pass costs about twice its forward pass. LoRA still needs the activation gradients but almost no weight gradients, which bounds its saving at one third:

```latex
\frac{C_{\mathrm{LoRA}}}{C_{\mathrm{FT}}} \approx \frac{2PT + 2PT}{2PT + 4PT} = \frac{2}{3}. \tag{6}
```

Per-step cost ignores how many steps a method needs. We therefore also report **time to target**: the training-only GPU time until development accuracy first reaches 99% (and 97%) of FT's mean best. For **deployment**, we report checkpoint size and batch-1 latency for FT and for unmerged and merged LoRA.

### 2.5 Capacity or optimisation

To ask whether a good rank-r solution exists, we truncate each FT update to its best rank-r approximation (Eckart–Young) in all 72 encoder linear matrices, then evaluate the resulting model:

```latex
\Delta W_r = U_r \Sigma_r V_r^{\top}, \qquad \Delta W = W_{\mathrm{FT}} - W_0 = U \Sigma V^{\top}. \tag{7}
```

If this oracle keeps FT's accuracy at rank r but LoRA trained at that rank does not, LoRA's gap is one of optimisation; if neither does, rank r lacks the capacity. For Wq and Wv we also report three properties of each update: its stable rank ‖ΔW‖²\_F / ‖ΔW‖²₂, the rank that holds 90% of its spectral energy, and its number of intruder dimensions \[5\]. An intruder dimension is one of the top ten singular vectors of the tuned matrix whose cosine similarity to every pretrained singular vector is below 0.5.

## 3 Experimental Results and Analysis

### 3.1 Accuracy

**LoRA comes within 0.9 points of FT on every task, and all-layer LoRA is ahead on RTE** (Table 2, Fig. 2). LoRA recovers 95–104% of the gap between the head-only floor and FT, and BitFit recovers 91–96%.

**Table 2. Test accuracy (%), mean ± standard deviation over three seeds.** Italic rows are Hu et al.'s reported numbers; † their RTE LoRA run starts from an MNLI-adapted checkpoint.

| Method | Trainable params (excl. head) | SST-2 acc ↑ | MRPC acc ↑ | MRPC F1 ↑ | RTE acc ↑ |
| --- | --- | --- | --- | --- | --- |
| *Hu et al. reported, FT \[1\]* | 125M | 94.8 | 90.2 | – | 78.7 |
| *Hu et al. reported, LoRA \[1\]* | 0.3M | 95.1 | 89.7 | – | 86.6† |
| Full FT | 124.1M (100%) | **94.0 ± 0.2** | **88.6 ± 0.4** | **91.8 ± 0.3** | 77.1 ± 1.9 |
| LoRA-qv | 0.29M (0.24%) | 93.5 ± 0.1 | 88.4 ± 0.8 | 91.7 ± 0.5 | 76.3 ± 0.8 |
| LoRA-all | 1.33M (1.06%) | 93.7 ± 0.3 | 87.8 ± 0.1 | 91.3 ± 0.2 | **78.0 ± 0.6** |
| BitFit | 0.10M (0.08%) | 93.0 ± 0.8 | 87.2 ± 1.0 | 90.9 ± 0.5 | 76.3 ± 2.6 |
| Head-only | 0 | 83.2 ± 0.7 | 73.0 ± 1.4 | 82.0 ± 0.8 | 57.2 ± 0.8 |

&#91;image: Fig. 2: test accuracy against trainable parameters\]

**Fig. 2. Accuracy against trainable parameters (excluding the head); bars show ±1 standard deviation over three seeds.** On RTE, the seed spread of FT and BitFit is wider than any gap between methods.

Our FT numbers are close to Hu et al.'s. Our LoRA numbers are lower, most of all on RTE (76.3 vs 86.6). There Hu et al. start from an MNLI-adapted checkpoint, train for 30–80 epochs, and select on the set we test on. The head-only floor sits 10–20 points below FT, so the comparison is far from saturated. BitFit, with 0.08% of the parameters, is within 1.2 points of LoRA-qv on every task. At this scale, training few parameters matters more than whether they form a low-rank update.

**Equivalence.** Both LoRA configurations are *equivalent* to FT on SST-2 (Table 3), though only narrowly after Holm correction (p = 0.051 and 0.063). On MRPC and RTE, every verdict is *inconclusive*. The MRPC intervals reach just past −1, and the RTE intervals span about ±4 points, since FT's own seeds ranged from 75.1 to 78.7 there. No comparison is *inferior*, and McNemar's test finds no evidence that LoRA and FT make different errors (all p ≥ 0.26).

**Table 3. Equivalence of LoRA and FT** (paired differences over three seeds, LoRA minus FT, in accuracy points).

| LoRA | Task | Mean diff. | 90% CI | δ | Verdict | Holm TOST p | McNemar p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LoRA-qv | SST-2 | −0.46 | \[−0.79, −0.12\] | 1 | equivalent | 0.063 | 0.26 |
| LoRA-qv | MRPC | −0.25 | \[−1.07, +0.58\] | 1 | inconclusive | 0.117 | 0.84 |
| LoRA-qv | RTE | −0.84 | \[−5.12, +3.43\] | 2 | inconclusive | 0.256 | 0.59 |
| LoRA-all | SST-2 | −0.27 | \[−0.67, +0.13\] | 1 | equivalent | 0.051 | 0.47 |
| LoRA-all | MRPC | −0.82 | \[−1.68, +0.04\] | 1 | inconclusive | 0.500 | 0.36 |
| LoRA-all | RTE | +0.84 | \[−3.30, +4.99\] | 2 | inconclusive | 0.500 | 0.57 |

### 3.2 Computational cost

**LoRA-qv saves 40–50% of training memory and a third of step time. LoRA-all saves less memory and is slower per step than FT** (Table 4).

**Table 4. Training cost per method** (peak GPU memory and median time per optimizer step in the training runs, mean of three seeds; change relative to FT in brackets).

| Method | SST-2 memory (GB) | MRPC memory (GB) | RTE memory (GB) | SST-2 s/step | MRPC s/step | RTE s/step |
| --- | --- | --- | --- | --- | --- | --- |
| Full FT | 2.48 | 2.43 | 3.25 | 0.126 | 0.126 | 0.174 |
| LoRA-qv | 1.34 (−46%) | 1.22 (−50%) | 1.95 (−40%) | 0.083 (−34%) | 0.081 (−36%) | 0.113 (−35%) |
| LoRA-all | 1.78 (−28%) | 1.57 (−35%) | 2.80 (−14%) | 0.138 (+9%) | 0.133 (+6%) | 0.186 (+7%) |
| BitFit | 1.25 | 1.14 | 1.76 | 0.066 | 0.063 | 0.102 |
| Head-only | 0.62 | 0.67 | 0.80 | 0.038 | 0.035 | 0.048 |

**Memory.** Profiling at batch 32 shows why the saving is far smaller than the >99% cut in trainable parameters. FT holds 0.47 GB of weights, 1.69 GB of activations, 0.48 GB of gradients and 0.95 GB of Adam state. LoRA-qv removes the gradients and Adam state almost entirely, but it keeps the weights and 1.31 GB of activations. Because activations grow with batch size, the saving shrinks. From batch 16 to 64, LoRA-qv's saving falls from 46% to 34% (FT 2.45 → 4.76 GB, LoRA-qv 1.33 → 3.12 GB). LoRA-all's falls from 29% to zero, since its adapters on every matrix store extra activations.

**Time.** LoRA-qv's 34–36% per-step saving matches the bound of Eq. 6. The phase timings at batch 32 explain it. LoRA-qv's optimizer step is nearly free (0.003 vs 0.056 s) and its backward pass is 19% faster, but its forward pass is 50% slower, because each adapted matrix adds two small matrix products. That overhead grows with batch size, so in profiling the saving fell from 37% at batch 16 to 15% at batch 64. LoRA-all pays the overhead in all 72 matrices. It is slower per step than FT on every task, despite training only 1% of the parameters.

**Deployment.** LoRA checkpoints are 3.4 MiB (qv) and 7.3 MiB (all), against 475.5 MiB for FT. Unmerged adapters add 42–102% latency at batch size 1. Merging (Eq. 3) removes it, with no measurable change in outputs.

**Time to target.** Per-step savings do not carry over to the compute needed to reach FT's accuracy (Table 5). At 97% of FT's best, LoRA-qv is faster on SST-2 (by 9%) and MRPC (by 34%), but it reaches that target in only one RTE run. At 99%, it succeeded in only 2 of 9 runs, against FT's 7 of 9. LoRA-all is slower per step, yet it reached 99% in 8 of 9 runs and was the fastest of all on RTE (119 vs 188 s). Near FT's best accuracy, the cheaper configuration often does not get there at all.

**Table 5. Training GPU-seconds to first reach a target development accuracy** (fraction of FT's mean best; median over the seeds that reached it, with how many did; "–" = none did).

| Method | SST-2 97% | SST-2 99% | MRPC 97% | MRPC 99% | RTE 97% | RTE 99% |
| --- | --- | --- | --- | --- | --- | --- |
| Full FT | 76 (3/3) | 155 (3/3) | 103 (3/3) | 141 (2/3) | 114 (3/3) | 188 (2/3) |
| LoRA-qv | 69 (3/3) | 149 (1/3) | 68 (3/3) | 124 (1/3) | 148 (1/3) | – (0/3) |
| LoRA-all | 149 (3/3) | 244 (2/3) | 136 (3/3) | 229 (3/3) | 91 (3/3) | 119 (3/3) |
| BitFit | 130 (3/3) | – (0/3) | 72 (3/3) | 110 (1/3) | 245 (1/3) | – (0/3) |

### 3.3 Ablations

**Learning rate.** LoRA's best learning rate was 10–100 times FT's (Fig. 3), at or above the tenfold ratio reported for large language models \[6\]. On small data the usable window is narrow. On RTE, LoRA-all fell from 78.8% development accuracy at 3 × 10⁻⁴ to chance (50%) at 10⁻³, and BitFit collapsed the same way at 3 × 10⁻³. FT dropped from 79.6% to 65.2% between 2 × 10⁻⁵ and 5 × 10⁻⁵. On MRPC, the two LoRA configurations preferred opposite ends of the same grid, so one rate shared across configurations would have favoured one of them.

&#91;image: Fig. 3: development accuracy against learning rate\]

**Fig. 3. Best development accuracy against learning rate (seed 0, all 60 tuning runs).** LoRA's optimum lies one to two orders of magnitude above FT's.

**Rank, placement and data size** (Table 6). Raising LoRA-qv's rank from 1 to 8 adds 1.8 points on MRPC. At r = 64, training became unstable at the rate tuned for r = 8 (74.0 ± 8.0), which reflects tuning rather than capacity. Feed-forward-only LoRA at a matched budget scores 1.7 points below LoRA-qv, so the MLP-first recommendation for large language models \[6\] does not transfer to this encoder. Across SST-2 training sets of 500, 4,000 and 65,349 examples, LoRA-qv and FT stayed within 0.6 points of each other, with no trend.

**Table 6. Ablations** (test accuracy, %; mean ± standard deviation where two or more seeds ran).

| Ablation | Task | Configuration | Params (excl. head) | Test acc | Seeds |
| --- | --- | --- | --- | --- | --- |
| A1 rank | MRPC | LoRA-qv, r = 1 / 8 / 64 | 37k / 295k / 2.4M | 86.6 ± 0.5 / 88.4 ± 0.8 / 74.0 ± 8.0 | 2 / 3 / 2 |
| A2 placement | MRPC | FFN-only r = 3 vs LoRA-qv r = 8 | 276k vs 295k | 86.4 ± 0.5 vs 88.1 | 2 |
| A3 data | SST-2 | FT vs LoRA-qv, 500 examples | – | 89.2 vs 88.9 | 1 |
| A3 data | SST-2 | FT vs LoRA-qv, 4,000 examples | – | 91.5 vs 92.0 | 1 |
| A3 data | SST-2 | FT vs LoRA-qv, 65,349 examples | – | 94.0 vs 93.5 | 1 |

### 3.4 Capacity or optimisation?

**A rank-8 version of FT's own update keeps 98–101% of FT's accuracy** (Fig. 4). Rank 4 already keeps 99.3% on SST-2 and matches the full update on MRPC. On RTE, rank 8 keeps 98.1%, and rank 16 or more slightly exceeds the full update, which suggests the discarded directions carry noise as well as signal. Rank 1 costs 2.5–6.6 points. LoRA-qv trained at r = 8 reaches about the same accuracy as this rank-8 oracle (93.5, 88.4 and 76.3 against 93.2, 89.1 and 74.9), while adapting only 24 of its 72 matrices. A good low-rank solution therefore exists, and LoRA finds one of similar quality: its remaining gap to FT is not a shortage of rank.

&#91;image: Fig. 4: accuracy of the truncated FT update against rank\]

**Fig. 4. Test accuracy of FT's update truncated to rank r in all 72 encoder matrices (mean of two FT seeds); the dashed line is untruncated FT.**

**The updates nonetheless differ in structure** (Table 7). FT's updates have a median stable rank of 7–9, but they need 148–175 of 768 directions to hold 90% of their energy. They are a few dominant directions over a long tail, which truncation can discard cheaply. LoRA's updates are even more concentrated than rank 8 allows (stable rank 1.1–1.2). Only LoRA introduces intruder dimensions (0.17–0.85 per matrix, none for FT), which replicates Shuttleworth et al. \[5\] on a smaller encoder. LoRA reaches similar accuracy along directions that the pretrained weights did not contain, whereas FT mostly reweights existing ones.

**Table 7. Structure of the learned updates to Wq and Wv** (FT seeds 1–2; merged LoRA-qv adapters).

| Update | Task | Median stable rank | Median rank for 90% energy | Intruders per matrix |
| --- | --- | --- | --- | --- |
| FT | SST-2 / MRPC / RTE | 7.2 / 7.3 / 8.7 | 172 / 148 / 175 | 0 / 0 / 0 |
| LoRA-qv | SST-2 / MRPC / RTE | 1.2 / 1.1 / 1.2 | 2 / 1 / 2 | 0.85 / 0.83 / 0.17 |

### 3.5 Summary of findings

Table 8 answers the research question task by task, and Table 9 scores the pre-declared hypotheses.

**Table 8. LoRA relative to full FT** (accuracy for the better LoRA configuration; other ranges cover LoRA-qv and LoRA-all).

| Task | Accuracy vs FT | Verdict (Eq. 4) | Peak memory | Time per step | Runs reaching 99% of FT (qv / all / FT) | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- |
| SST-2 (65k) | −0.3 (LoRA-all) | equivalent | −28 to −46% | −34% (qv), +9% (all) | 1/3, 2/3, 3/3 | 3.4–7.3 vs 476 MiB |
| MRPC (3.3k) | −0.2 (LoRA-qv) | inconclusive | −35 to −50% | −36% (qv), +6% (all) | 1/3, 3/3, 2/3 | same |
| RTE (2.2k) | +0.8 (LoRA-all) | inconclusive | −14 to −40% | −35% (qv), +7% (all) | 0/3, 3/3, 2/3 | same |

**Table 9. Pre-declared hypotheses and outcomes.**

| Hypothesis | Outcome | Evidence |
| --- | --- | --- |
| H1 LoRA is equivalent to FT on SST-2 and MRPC \[1\] | Partly supported | Equivalent on SST-2; inconclusive on MRPC |
| H2 On RTE, LoRA is non-inferior and less seed-sensitive | Undecided | Interval too wide; SD 0.6–0.8 vs 1.9 |
| H3 The memory saving is far below the parameter cut and shrinks with batch size | Supported | 34–50%; 46% → 34% from batch 16 to 64 |
| H4 The per-step time saving is below \~30% | Mixed | 34–36% in training; 15–21% at batch 32–64 |
| H5 Accuracy saturates by r ≈ 4–8 \[1\] | Consistent | +1.8 from r = 1 to 8; oracle saturates at r = 4–8 |
| H6 FT's update has high effective rank; only LoRA has intruder dimensions \[4, 5\] | Supported | Table 7 |
| H7 The LoRA–FT gap depends on data size \[6\] | Not supported | Within ±0.6 from 500 to 65k examples |
| H8 A rank-64 truncation keeps ≥ 99% of FT's accuracy | Supported | ≥ 99.5% at r = 64; 98–101% at r = 8 |
| H9 The to-target saving is smaller than the per-step saving | Supported | LoRA-qv reached 99% in 2 of 9 runs |
| H10 FFN-only LoRA matches attention-only LoRA at equal budget \[6\] | Not supported | 1.7 points lower on MRPC |

**Practical reading.** If GPU memory or per-task storage is the constraint, LoRA-qv is the right choice. It halves memory at small batch sizes, shrinks checkpoints 140-fold, and costs under a point of accuracy. If the last point of accuracy matters, LoRA-all gets there more reliably, at FT's step time. BitFit does about as well as LoRA throughout. The memory argument for LoRA weakens as batches and sequences grow, because activations, not parameters, then dominate memory.

## 4 Conclusion

### 4.1 Conclusion

Can LoRA achieve performance comparable to full fine-tuning while reducing computational requirements? For RoBERTa-base on GLUE, **yes for accuracy and memory, and only partly for compute.** LoRA is within a point of FT on every task and statistically equivalent on SST-2; on the two small tasks, three seeds cannot decide. Storage falls 140-fold, and training memory by 40–50% at small batch sizes, though this saving shrinks as activations grow. The compute saving is capped at about a third per step, all-layer LoRA is slower than FT, and near FT's best accuracy the cheaper configuration rarely arrives. Trainable-parameter counts, the usual efficiency measure, overstate every one of these savings. The remaining gap is not a lack of rank. A rank-8 truncation of FT's update keeps its accuracy, and LoRA comes close to that oracle, but by a different route, with intruder dimensions that FT never shows.

### 4.2 Limitations and failure cases

**Scope.** We study one 125M-parameter encoder on three English classification tasks. The evidence that LoRA lags FT comes mostly from 7B-scale generative models \[4, 6\].

**Statistical power.** Three seeds and test sets of 277–872 examples leave wide intervals. The *inconclusive* verdicts mean the experiment could not decide, not that the methods differ. The ablations use one or two seeds.

**Tuning and measurement.** Seven of fifteen chosen learning rates fell on a grid edge, SST-2 was tuned and trained for one epoch, and seed 0 serves for both tuning and reporting. Costs come from one GPU type. The truncation oracle treats each matrix independently, so it is a lower bound on what a jointly chosen rank-r update could achieve.

**Failure cases.** Too-high learning rates collapsed small-data training: on RTE, LoRA-all and BitFit stayed at 50%, and FT fell to 65%. LoRA at r = 64 was unstable at the rate tuned for r = 8. Before deterministic cuBLAS settings were enforced, same-seed runs differed by up to a point (FT on RTE: 74.4 vs 75.5).

### 4.3 Future work

Natural next steps are more seeds to decide equivalence on the small tasks, a learning rate tuned per rank, and a 0.5–1B generative model. Variants such as rsLoRA \[11\] and DoRA \[12\] could be judged by how close they come to the rank-r oracle.

## References

1. Hu, E.J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., Chen, W.: LoRA: Low-rank adaptation of large language models. In: ICLR (2022). [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
2. Liu, Y., et al.: RoBERTa: A robustly optimized BERT pretraining approach. arXiv preprint (2019). [arXiv:1907.11692](https://arxiv.org/abs/1907.11692)
3. Wang, A., Singh, A., Michael, J., Hill, F., Levy, O., Bowman, S.R.: GLUE: A multi-task benchmark and analysis platform for natural language understanding. In: ICLR (2019). [arXiv:1804.07461](https://arxiv.org/abs/1804.07461)
4. Biderman, D., et al.: LoRA learns less and forgets less. Transactions on Machine Learning Research (2024). [arXiv:2405.09673](https://arxiv.org/abs/2405.09673)
5. Shuttleworth, R., Andreas, J., Torralba, A., Sharma, P.: LoRA vs full fine-tuning: An illusion of equivalence. In: NeurIPS (2025). [arXiv:2410.21228](https://arxiv.org/abs/2410.21228)
6. Schulman, J., Thinking Machines Lab: LoRA without regret. Thinking Machines Lab: Connectionism (2025). [thinkingmachines.ai/blog/lora](https://thinkingmachines.ai/blog/lora/)
7. Ben Zaken, E., Ravfogel, S., Goldberg, Y.: BitFit: Simple parameter-efficient fine-tuning for transformer-based masked language-models. In: ACL (2022). [arXiv:2106.10199](https://arxiv.org/abs/2106.10199)
8. Houlsby, N., et al.: Parameter-efficient transfer learning for NLP. In: ICML (2019). [arXiv:1902.00751](https://arxiv.org/abs/1902.00751)
9. Li, X.L., Liang, P.: Prefix-tuning: Optimizing continuous prompts for generation. In: ACL (2021). [arXiv:2101.00190](https://arxiv.org/abs/2101.00190)
10. Aghajanyan, A., Gupta, S., Zettlemoyer, L.: Intrinsic dimensionality explains the effectiveness of language model fine-tuning. In: ACL (2021). [arXiv:2012.13255](https://arxiv.org/abs/2012.13255)
11. Kalajdzievski, D.: A rank stabilization scaling factor for fine-tuning with LoRA. arXiv preprint (2023). [arXiv:2312.03732](https://arxiv.org/abs/2312.03732)
12. Liu, S.Y., et al.: DoRA: Weight-decomposed low-rank adaptation. In: ICML (2024). [arXiv:2402.09353](https://arxiv.org/abs/2402.09353)
13. Schuirmann, D.J.: A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. Journal of Pharmacokinetics and Biopharmaceutics 15(6), 657–680 (1987)
14. Mangrulkar, S., Gugger, S., Debut, L., Belkada, Y., Paul, S., Bossan, B.: PEFT: State-of-the-art parameter-efficient fine-tuning methods. GitHub (2022). [github.com/huggingface/peft](https://github.com/huggingface/peft)
