# LoRA vs full fine-tuning — paper draft

Dec 14, 2026 · @Karam

**Abstract.** Low-rank adaptation (LoRA) is widely reported to match full fine-tuning (FT) at a fraction of the cost, usually on the evidence of trainable-parameter counts and single runs. We test the claim under a controlled protocol: RoBERTa-base on three GLUE tasks whose training sets differ 29-fold, five methods with equal tuning budgets, three paired seeds, a pre-declared equivalence margin, and costs measured on one GPU type. LoRA is statistically equivalent to FT on SST-2. On MRPC and RTE it is within one point of FT, but three seeds cannot decide equivalence there. Its memory and storage savings are large. Attention-only LoRA needs 40–50% less training memory, and its checkpoints are 140 times smaller, although the memory saving shrinks from 46% to 34% as batch size grows. Its compute saving is bounded. The 34–36% per-step saving sits at a two-thirds analytical limit, all-layer LoRA is slower per step than FT, and attention-only LoRA reached 99% of FT's accuracy in only two of nine runs. Truncating FT's own update to rank 8 keeps 98–101% of its accuracy, while LoRA's updates introduce intruder dimensions that FT's do not. LoRA's shortfall is therefore not a lack of rank.

## 1 Introduction and Background

### 1.1 Introduction

Adapting a pretrained transformer to a downstream task usually means full fine-tuning (FT): every weight is updated \[7, 8\]. Each task then needs its own copy of the model, and training must hold gradients and optimizer state for all parameters. Parameter-efficient fine-tuning (PEFT) trains a small set of parameters instead. LoRA \[1\], which learns a low-rank update beside each frozen weight matrix, has become the default choice, and Hu et al. report that it matches or exceeds FT on GLUE while training a fraction of a percent of the parameters.

Two gaps make that claim harder to use than it looks. First, later evidence is conditional. LoRA can learn less than FT on large, hard datasets \[3\], can reach equal accuracy through structurally different solutions \[4\], and depends on where it is applied and how it is tuned \[5\]. Second, efficiency is usually reported as trainable-parameter counts or per-step cost. Those say little about the memory a GPU must hold or the compute needed to reach a given accuracy. Comparisons are also often single runs, with no criterion for "comparable" stated in advance.

We ask whether LoRA reaches accuracy comparable to FT while reducing computational requirements, in a small, fully controlled setting. We fine-tune RoBERTa-base on three GLUE tasks whose training sets differ in size by a factor of 29, compare five methods tuned with equal budgets on paired seeds, and decide "comparable" with a pre-declared equivalence margin and the two one-sided tests procedure. Our contributions are:

1. A controlled comparison of LoRA and FT with paired seeds and equivalence testing, for both an attention-only and an all-layer LoRA configuration.
2. A measured, decomposed efficiency profile (memory by component and batch size, time per step by phase, and compute to reach a target accuracy), set against simple analytical bounds.
3. Two analyses of the learned updates, a rank-truncation oracle and intruder-dimension counts, showing that LoRA's gap is not a shortage of rank. These are complemented by learning-rate, rank, placement and data-size ablations.

In short, LoRA's storage and memory savings are large and its accuracy is close, but its per-step compute saving is bounded at about a third, and it rarely reaches FT's best accuracy at all. A rank-8 version of FT's own update would have sufficed, so the limit lies in how LoRA's update is found, not in its rank (Section 3).

### 1.2 Parameter-efficient fine-tuning and LoRA

Pretrained transformers such as RoBERTa \[7\] are usually adapted to downstream tasks, for example those in GLUE \[8\], by full fine-tuning (FT), which makes every weight trainable:

```latex
W = W_0 + \Delta W, \qquad \Delta W \in \mathbb{R}^{d \times k} \text{ fully trainable.} \tag{1}
```

Each task then needs its own full model copy, and training needs gradients and optimizer state for every parameter. With Adam in mixed precision this amounts to about 16 bytes per trainable parameter (fp32 weights, gradients and two moment estimates), roughly 2 GB for a 125M-parameter model before any activations are stored. In this work, we measure these costs directly rather than infer them from parameter counts.

Parameter-efficient fine-tuning (PEFT) trains a small set of parameters instead. Adapters \[9\] insert bottleneck modules between layers, which adds inference latency. Prefix tuning \[10\] and prompt tuning \[11\] learn continuous vectors that occupy sequence positions. Selective methods such as BitFit \[6\] train only the bias terms, about 0.08–0.09% of BERT's parameters. Reparameterisation methods constrain the form of the update itself. He et al. \[12\] show that these families can be viewed as different modifications of the same hidden states. We include BitFit as the selective-tuning baseline and leave adapters and prompt-based methods out of scope to keep the per-seed budget affordable.

LoRA \[1\] builds on the observation that fine-tuning has a low intrinsic dimension \[13\]: optimising only about 200 randomly projected parameters lets RoBERTa reach 90% of full fine-tuning performance on MRPC \[2\]. Hu et al. hypothesise that the update ΔW also has a low intrinsic rank and factorise it:

```latex
h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x, \quad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d,k), \quad A \sim \mathcal{N}(0, \sigma^2),\; B = 0. \tag{2}
```

Because B starts at zero, ΔW = 0 at initialisation and training starts from the pretrained function. The update costs r(d + k) parameters per adapted matrix; for RoBERTa-base with r = 8 on Wq and Wv in all 12 layers:

```latex
2 \times 12 \times r(d + k) = 2 \times 12 \times 8 \times (768 + 768) = 294{,}912 \approx 0.24\% \text{ of } 125\text{M}. \tag{3}
```

After training, the scaled product is merged into the frozen weight, so the deployed model has its original shape and no extra latency (Fig. 1):

```latex
W = W_0 + \frac{\alpha}{r} B A. \tag{4}
```

The savings are nonetheless partial. Gradients must still pass through the frozen W₀ to reach earlier layers, so the forward pass, the stored activations and the activation gradients cost the same as in FT; only the weight gradients and optimizer state for W₀ disappear:

```latex
\frac{\partial \mathcal{L}}{\partial x} = \Big(W_0 + \frac{\alpha}{r} B A\Big)^{\!\top} \frac{\partial \mathcal{L}}{\partial h}, \qquad \frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r} \frac{\partial \mathcal{L}}{\partial h} (A x)^{\top}, \qquad \frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r} B^{\top} \frac{\partial \mathcal{L}}{\partial h}\, x^{\top}, \qquad \frac{\partial \mathcal{L}}{\partial W_0} \text{ not computed.} \tag{5}
```

We test the low-rank hypothesis directly by measuring the spectrum of the FT update ΔW and by truncating it to rank r.

*Diagram: LoRA trains two small factors beside a frozen weight, then merges them (Fig. 1 · LoRA training and merge)*

**Fig. 1. LoRA reparameterisation and merge.** During training (left), W₀ is frozen and only the low-rank factors A and B receive gradients, yet every input still passes through W₀. For inference (right), the scaled product (α/r)BA is folded into W₀, so the deployed layer keeps its original shape and adds no latency.

### 1.3 Evidence on LoRA vs full fine-tuning

Hu et al. \[1\] report that LoRA matches or exceeds FT on GLUE with RoBERTa and DeBERTa, and on GPT-3 175B cuts training memory from 1.2 TB to 350 GB. Their RoBERTa-base LoRA runs on MRPC and RTE, however, start from an MNLI-adapted checkpoint (App. D.1), so the RTE gap over FT is not a like-for-like comparison. Later work makes the picture conditional. On Llama-2-7B for code and mathematics, LoRA underperforms FT, especially in continued pretraining, yet forgets less of the source domain, while FT learns perturbations of 10–100× higher rank \[3\]. Shuttleworth et al. \[4\] find that equal accuracy can hide structurally different solutions: LoRA introduces high-ranking "intruder dimensions" that FT does not, and these track forgetting. Schulman et al. \[5\] report that LoRA matches FT on small-to-medium instruction and reasoning datasets when applied to all layers (attention-only LoRA clearly trails MLP-only LoRA) with a learning rate about 10× higher, but falls behind once the data exceed its capacity. Most of this evidence comes from 7B-scale models and single runs; we ask whether the same conditions appear in a small, fully controlled setting with measured costs, several seeds and an equivalence test.

Several variants address LoRA's limits: QLoRA \[14\] quantises the frozen base model to 4 bits, AdaLoRA \[15\] allocates rank adaptively across matrices, DoRA \[16\] trains magnitude and direction separately, and rsLoRA \[17\] argues that scaling by α/√r rather than α/r stabilises training at high rank. The scaling rule matters for our rank ablation: we hold α/r = 2 fixed, following the α = 2r recommendation of \[3,4\], and flag this choice.

## 2 Research Question and Methodology

This section fixes what counts as an answer before any result is seen. Section 2.1 states the research question, the equivalence criterion and the hypotheses. Sections 2.2 and 2.3 describe the model, data, methods and training protocol. Section 2.4 defines how computational cost is measured, and Section 2.5 the analyses used to explain the results. All protocol details were fixed before the main runs; where the time budget forced a reduction (three seeds, smaller ablations), we say so.

### 2.1 Research question and hypotheses

We ask whether LoRA reaches accuracy comparable to full fine-tuning (FT) while reducing computational requirements. To make "comparable" testable, we fixed an equivalence margin δ before any run. For each seed s, both methods start from the same classifier-head initialisation and see the same data order, so the paired difference dₛ = Acc\_LoRA(s) − Acc\_FT(s) removes most seed-to-seed noise. LoRA is declared **equivalent** to FT when the 90% confidence interval of the mean paired difference lies inside \[−δ, +δ\], which is the two one-sided tests procedure (TOST) at α = 0.05 \[19\]:

```latex
\bar d \pm t_{0.95,\,n-1}\, \frac{s_d}{\sqrt{n}} \subset [-\delta, +\delta] \quad \Longleftrightarrow \quad \text{equivalent}. \tag{6}
```

We set δ = 1.0 accuracy point for SST-2 and MRPC and δ = 2.0 for RTE, whose 277-example evaluation set makes a single example worth 0.36 points. Each comparison receives one of four verdicts: *equivalent*, *non-inferior* (lower bound above −δ, upper bound above +δ), *inferior* (upper bound below −δ), or *inconclusive* (interval too wide to decide). For every cost metric m we report the relative saving 1 − m(LoRA)/m(FT), measured in the same script on the same GPU.

The study tests ten hypotheses, each tied to prior work:

- **H1** LoRA is equivalent to FT on SST-2 and MRPC \[1\].
- **H2** On RTE, LoRA is at least non-inferior and has lower seed variance than FT.
- **H3** LoRA's peak-memory saving is far smaller than its >99% cut in trainable parameters, and shrinks as batch size and sequence length grow.
- **H4** LoRA's per-step time saving is below \~30% (Section 2.4).
- **H5** Accuracy saturates by rank r ≈ 4–8 \[1\].
- **H6** The FT update has much higher effective rank than r, and LoRA introduces intruder dimensions that FT does not \[3, 4\].
- **H7** The LoRA–FT gap depends on training-set size, in either direction \[5\].
- **H8** Truncating the FT update to rank r ≤ 64 keeps ≥ 99% of FT accuracy.
- **H9** LoRA's saving in compute-to-target-accuracy is smaller than its per-step saving.
- **H10** At a matched parameter budget, FFN-only LoRA matches or beats attention-only LoRA \[5\].

### 2.2 Models, data and methods

**Model.** All experiments fine-tune the pretrained `roberta-base` checkpoint (124.6M parameters) \[7\], for which Hu et al. report both LoRA and FT results on GLUE \[1, Table 2\].

**Data.** We use three GLUE tasks \[8\] whose training sets differ in size by a factor of 29 (Table 1). GLUE test labels are not public, so the official validation set serves as our test set. A stratified development set was carved once from each training set (split seed 42) and is shared by every method and seed; all model selection uses it, and test accuracy is read once per run. Two choices separate our setting from Hu et al.'s. They selected on the validation set, and they started their MRPC and RTE LoRA runs from an MNLI-adapted checkpoint \[1, App. D.1\]. We start every run from the pretrained model, so our RTE scores are not expected to reach their 86.6.

**Table 1. Tasks and splits.** Maximum length covers at least 99.9% of tokenised training examples.

| Task | Type | Train | Dev | Test | Metric | Max length |
| --- | --- | --- | --- | --- | --- | --- |
| SST-2 | Sentiment | 65,349 | 2,000 | 872 | Accuracy | 128 |
| MRPC | Paraphrase | 3,268 | 400 | 408 | Accuracy, F1 | 256 |
| RTE | Entailment | 2,240 | 250 | 277 | Accuracy | 256 |

**Methods.** We compare five methods. *Full FT* (M1) trains all 124.6M parameters. *LoRA-qv* (M2) adapts Wq and Wv in every layer with r = 8, which is Hu et al.'s configuration: 294,912 adapter parameters (0.24%). *LoRA-all* (M3) adapts Wq, Wk, Wv, Wo and both feed-forward matrices with r = 8: 1,327,104 parameters (1.06%). *BitFit* (M4) trains only the 102,144 bias terms (0.08%) \[6\]. *Head-only* (M5) trains the classifier alone and serves as the floor. M2–M5 also train the 592,130-parameter classification head, which is larger than LoRA-qv's adapters, so we report trainable parameters with and without it. Because attention-only LoRA trails MLP-only LoRA on large language models \[5\], we report every verdict for both LoRA configurations and answer the research question with the better one; M2 stands as the replication of Hu et al. To place LoRA between the floor and the ceiling, we report the share of the FT–floor gap it recovers:

```latex
G = \frac{\mathrm{Acc}_{\mathrm{LoRA}} - \mathrm{Acc}_{\text{head-only}}}{\mathrm{Acc}_{\mathrm{FT}} - \mathrm{Acc}_{\text{head-only}}}. \tag{7}
```

**Ablations.** *A1 (rank):* LoRA-qv on MRPC with r ∈ {1, 8, 64}. *A2 (placement at a fixed budget):* LoRA on the feed-forward layers only (r = 3, 276,480 parameters) against LoRA-qv (294,912) on MRPC. *A3 (data size):* FT and LoRA-qv on nested, stratified SST-2 subsets of 500 and 4,000 examples, each trained for at least 1,000 steps, plus the full set. A1 and A2 use two seeds per new configuration and A3 one; they are indicative, not tests.

### 2.3 Training and tuning protocol

**Shared settings.** Every method uses AdamW (β = 0.9, 0.999), a linear schedule with 6% warm-up, gradient clipping at 1.0, model dropout 0.1 and fp16 mixed precision with fp32 master weights. Weight decay of 0.01 applies to all trainable weights except biases and LayerNorm parameters, the same rule for every method. Batch size is 32 for SST-2 and 16 for MRPC and RTE, and training runs for 1 epoch on SST-2 (65k examples) and 20 on MRPC and RTE. The long budget on the small tasks allows for LoRA's slower convergence; Hu et al. trained for 30–80 epochs \[1, Table 9\]. The development set is evaluated every 200 steps on SST-2 and every half epoch on the other tasks, and the checkpoint with the best development accuracy is the one tested.

**LoRA settings.** We set α = 2r (α = 16 at r = 8), with LoRA dropout 0.1, Gaussian A and zero B. This departs from Hu et al.'s α = 8 \[1, Table 9\] for two reasons. Biderman et al. recommend α = 2r \[3, §4.7\], and Shuttleworth et al. find that it produces fewer intruder dimensions and better generalisation than a fixed α = 8 \[4, §4\]. Holding α/r constant also keeps the update's scale fixed across ranks, so the rank ablation does not silently change the effective learning rate.

**Equal tuning.** LoRA's best learning rate is roughly ten times FT's \[5\], so a shared rate would handicap one method. Each method instead receives its own grid of four learning rates, all selected on the development set with seed 0: FT {1, 2, 3, 5}×10⁻⁵; LoRA {1, 3, 5, 10}×10⁻⁴; BitFit {1, 5, 10, 30}×10⁻⁴; head-only {1, 5, 10, 50}×10⁻⁴. Ties go to the smaller rate. Seven of the fifteen chosen rates fell on a grid edge (Section 4.2 discusses this).

**Seeds.** We run three seeds per task: seed 0 is the tuning run at the chosen learning rate, whose configuration is identical, and seeds 1 and 2 are new. The seed is set before the model is built, so the classifier head starts identically for every method. cuBLAS and cuDNN run in deterministic mode. Seed 0 is used both for tuning and for reporting, a small optimistic bias we note in Section 4.

### 2.4 Efficiency measurement

Accuracy comes from the training runs; cost comes from separate profiling runs with fixed-shape batches, because real batches vary in length and would add noise. All profiling runs on one GPU type, an NVIDIA Tesla T4 (15 GB) on Kaggle, with Python 3.13, PyTorch 2.11, Transformers 5.20, PEFT 0.21 and Datasets 4.8. For each method we profile batch sizes {16, 32, 64} at sequence length 128. Running out of memory is recorded as a result.

**Memory.** We record peak allocated memory and split it into weights, forward activations, gradients and optimizer state by reading allocated memory after loading, after the first forward pass, after the first backward pass and after the first optimizer step. With P parameters, Pₜ of them trainable, and Adam in mixed precision, the expected peak is

```latex
M_{\mathrm{FT}} \approx 16P + A(b, L), \qquad M_{\mathrm{LoRA}} \approx 4P + 16P_t + A'(b, L), \tag{8}
```

where A is activation memory at batch size b and length L. For RoBERTa-base the parameter-dependent terms are about 2.0 GB and 0.5 GB, so LoRA's saving is bounded by optimizer state while activations grow with b·L.

**Time and energy.** After 20 warm-up steps we time 150 optimizer steps with CUDA events and report the median, split into forward pass, backward pass and optimizer step. GPU power is sampled at 10 Hz and integrated to joules. FT's backward pass computes activation and weight gradients (about 4PT FLOPs for T tokens); LoRA still needs the activation gradients but almost no weight gradients, which bounds its saving:

```latex
\frac{C_{\mathrm{LoRA}}}{C_{\mathrm{FT}}} \approx \frac{2PT + 2PT}{2PT + 4PT} = \frac{2}{3}. \tag{9}
```

**Time to target.** Per-step cost ignores how many steps a method needs. We therefore also report the compute needed to first reach a target development accuracy: 99% of FT's mean best development accuracy (97% as a secondary target). Every run used the same GPU type, so cost is the measured training-only GPU time up to that point, with evaluation time excluded. Runs that never reach the target are reported as such.

**Deployment.** We measure inference latency at batch sizes 1 and 32 (median of 100 passes) for FT, unmerged LoRA and merged LoRA, check that merging changes no output beyond numerical precision, and record checkpoint size on disk.

### 2.5 Analysis methods

**Statistics.** Besides TOST (Eq. 6), we run Welch's t-test as an unpaired check, Levene's test for the variance claim in H2, and McNemar's test on per-example predictions to see whether the methods make different errors. The three task-level comparisons are Holm-corrected.

**Capacity or optimisation.** To ask whether a good rank-r solution exists, we truncate each FT update to its best rank-r approximation (Eckart–Young):

```latex
\Delta W_r = U_r \Sigma_r V_r^{\top}, \qquad \Delta W = W_{\mathrm{FT}} - W_0 = U \Sigma V^{\top}. \tag{10}
```

The oracle applies ΔW\_r to all 72 encoder linear matrices and keeps FT's embeddings, biases, LayerNorms and classifier head, then is evaluated on the test set. If the oracle keeps FT accuracy at rank r but LoRA trained at that rank does not, the gap is one of optimisation rather than capacity; if neither does, rank r lacks the capacity.

**Structure of the updates.** For Wq and Wv in each layer we report the stable rank of the FT update, ‖ΔW‖²\_F / ‖ΔW‖²₂, the rank needed for 90% of its spectral energy, and the number of intruder dimensions: singular vectors among the top ten of the tuned matrix whose highest cosine similarity to any pretrained singular vector falls below ε ∈ {0.3, 0.5, 0.7} \[4\].

**Failure cases.** We report every seed, flag runs that end within two points of the majority baseline, and count the test examples that only FT or only LoRA classifies correctly.

## 3 Experimental Results and Analysis

### 3.1 Main comparison

**Averaged over three seeds, LoRA comes within 0.9 points of FT on every task, and all-layer LoRA is ahead on RTE** (Table 2). Measured by Eq. 7, LoRA recovers 95–104% of the distance between the head-only floor and FT, and BitFit 91–96%.

**Table 2. Test accuracy (%) of each method, mean ± standard deviation over three seeds** at the tuned learning rate. The italic rows are Hu et al.'s reported numbers; † their RTE LoRA run starts from an MNLI-adapted checkpoint.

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

**Fig. 2. Accuracy against trainable parameters (excluding the head), one panel per task; bars show ±1 standard deviation over three seeds.** LoRA and BitFit sit within about a point of FT with roughly 100 to 1,200 times fewer trainable parameters. On RTE the seed spread of FT and BitFit is wider than any gap between methods.

**Task performance.** On SST-2, LoRA-all trails FT by 0.3 points and LoRA-qv by 0.5. On MRPC, LoRA-qv is 0.2 points behind and LoRA-all 0.8. On RTE, the smallest task, LoRA-all is 0.8 points ahead of FT and LoRA-qv 0.8 behind. RTE is also where seeds disagree most: FT ranged from 75.1 to 78.7 across seeds (Fig. 2). LoRA's seed spread there was less than half of FT's (standard deviations of 0.6–0.8 against 1.9), as H2 predicted. Three seeds cannot establish a difference in variance, however.

**Against Hu et al.** Our FT numbers sit close to the reported ones (94.0 vs 94.8, 88.6 vs 90.2, 77.1 vs 78.7). Our LoRA numbers sit lower, most visibly on RTE (76.3 vs 86.6 for LoRA-qv). Three differences explain much of this. Hu et al. start RTE from an MNLI-adapted checkpoint, train for 30–80 epochs rather than 1–20, and select on the validation set we use for testing.

**The simplest baseline is competitive.** BitFit trains 0.08% of the parameters. It trails LoRA-qv by 0.5 points on SST-2 and 1.2 on MRPC, and ties it on RTE, though it is the most seed-sensitive method (standard deviation 2.6 on RTE). At this scale, having few trainable parameters matters more than whether they form a low-rank update.

**Equivalence.** With paired seeds, Eq. 6 can now be applied (Table 3). Both LoRA configurations are *equivalent* to FT on SST-2: the 90% intervals of the paired differences lie inside ±1 point. On MRPC and RTE every verdict is *inconclusive*. The MRPC intervals reach just past −1, and the RTE intervals span about ±4 points, wider than the ±2 margin. No comparison is *inferior*. After Holm correction across the three tasks, the SST-2 TOST p-values are 0.051 and 0.063, so the SST-2 verdict is borderline. McNemar's test finds no evidence that LoRA and FT make different errors (all p ≥ 0.26). H1 therefore holds for SST-2 and is undecided for MRPC, and the non-inferiority claim of H2 is undecided.

**Table 3. Equivalence of LoRA and FT** (paired differences over three seeds, LoRA minus FT, in accuracy points).

| LoRA | Task | Mean difference | 90% CI | δ | Verdict | Holm-adj. TOST p | McNemar p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LoRA-qv | SST-2 | −0.46 | \[−0.79, −0.12\] | 1 | equivalent | 0.063 | 0.26 |
| LoRA-qv | MRPC | −0.25 | \[−1.07, +0.58\] | 1 | inconclusive | 0.117 | 0.84 |
| LoRA-qv | RTE | −0.84 | \[−5.12, +3.43\] | 2 | inconclusive | 0.256 | 0.59 |
| LoRA-all | SST-2 | −0.27 | \[−0.67, +0.13\] | 1 | equivalent | 0.051 | 0.47 |
| LoRA-all | MRPC | −0.82 | \[−1.68, +0.04\] | 1 | inconclusive | 0.500 | 0.36 |
| LoRA-all | RTE | +0.84 | \[−3.30, +4.99\] | 2 | inconclusive | 0.500 | 0.57 |

### 3.2 Computational efficiency

**LoRA-qv saves 40–50% of training memory and about a third of step time. LoRA-all saves less memory and is slower per step than FT** (Table 4, averaged over three seeds). All runs used the same T4 GPU, batch sizes and length limits.

**Table 4. Training cost per method** (peak allocated GPU memory and median training time per optimizer step from the training runs, mean of three seeds; change relative to full FT in brackets).

| Method | SST-2 memory (GB) | MRPC memory (GB) | RTE memory (GB) | SST-2 s/step | MRPC s/step | RTE s/step |
| --- | --- | --- | --- | --- | --- | --- |
| Full FT | 2.48 | 2.43 | 3.25 | 0.126 | 0.126 | 0.174 |
| LoRA-qv | 1.34 (−46%) | 1.22 (−50%) | 1.95 (−40%) | 0.083 (−34%) | 0.081 (−36%) | 0.113 (−35%) |
| LoRA-all | 1.78 (−28%) | 1.57 (−35%) | 2.80 (−14%) | 0.138 (+9%) | 0.133 (+6%) | 0.186 (+7%) |
| BitFit | 1.25 | 1.14 | 1.76 | 0.066 | 0.063 | 0.102 |
| Head-only | 0.62 | 0.67 | 0.80 | 0.038 | 0.035 | 0.048 |

**Memory.** A training parameter costs about 16 bytes in mixed precision (Eq. 8). LoRA's >99% cut in trainable parameters therefore removes almost all gradient and optimizer memory, but it cannot touch the weights or the activations. Profiling at batch 32 and length 128 shows the split directly. FT holds 0.47 GB of weights, 1.69 GB of forward activations, 0.48 GB of gradients and 0.95 GB of Adam state. LoRA-qv holds the same weights, 1.31 GB of activations, and under 0.01 GB of gradients and optimizer state. The saving therefore shrinks as activations grow (Table 5). From batch 16 to 64, LoRA-qv's saving falls from 46% to 34%, and LoRA-all's from 29% to zero: at batch 64 it needs the same 4.7 GB as FT, because its adapters on all six matrices of every layer store extra activations for the backward pass. This supports H3.

**Table 5. Profiled peak memory and time per step by batch size** (sequence length 128, 150 timed steps; change relative to full FT in brackets).

| Method | Memory b=16 (GB) | Memory b=32 | Memory b=64 | s/step b=16 | s/step b=32 | s/step b=64 |
| --- | --- | --- | --- | --- | --- | --- |
| Full FT | 2.45 | 3.22 | 4.76 | 0.145 | 0.225 | 0.406 |
| LoRA-qv | 1.33 (−46%) | 1.92 (−40%) | 3.12 (−34%) | 0.091 (−37%) | 0.177 (−21%) | 0.344 (−15%) |
| LoRA-all | 1.74 (−29%) | 2.74 (−15%) | 4.74 (0%) | 0.152 (+5%) | 0.272 (+21%) | 0.529 (+30%) |
| BitFit | 1.23 | 1.73 | 2.73 | 0.084 | 0.160 | 0.307 |
| Head-only | 0.58 | 0.62 | 0.71 | 0.036 | 0.073 | 0.142 |

**Time.** In the training runs, LoRA-qv's per-step saving of 34–36% sits at the two-thirds compute bound of Eq. 9. It slightly exceeds the 30% that H4 set in advance. In fixed-shape profiling, the saving fell from 37% at batch 16 to 15% at batch 64. H4 therefore holds for larger batches only. The phase timings at batch 32 explain the pattern. LoRA-qv's backward pass was 19% faster than FT's (0.094 vs 0.116 s) and its optimizer step almost free (0.003 vs 0.056 s). Its forward pass, however, was 50% slower (0.077 vs 0.052 s), because every adapted matrix adds two small matrix products and a dropout. That forward overhead grows with batch size, while the optimizer saving does not. LoRA-all adds the overhead to all 72 linear matrices and ends up slower per step than FT on every task, despite training 1% of the parameters. Fewer trainable parameters do not imply faster training.

**Deployment.** A LoRA-qv checkpoint is 3.4 MiB, and a LoRA-all checkpoint 7.3 MiB, against 475.5 MiB for FT. Unmerged, the adapters add latency: LoRA-qv took 39.6 ms per batch of one against FT's 27.8 ms (+42%), and LoRA-all 56.3 ms (+102%). Merging the adapter into W₀ (Eq. 4) removed nearly all of it (29.3 and 26.2 ms) without changing any output measurably.

**Time to target.** Per-step savings do not carry over to the compute needed to reach a given accuracy (Table 6). At 97% of FT's best development accuracy, LoRA-qv got there faster on SST-2 (69 vs 76 s, a 9% saving) and on MRPC (68 vs 103 s, 34%). On RTE it got there in only one of three runs, and more slowly. At the stricter 99% target, LoRA-qv succeeded in only two of its nine runs, while FT reached it in seven of nine. LoRA-all is slower per step, but it reached 99% in eight of nine runs. On RTE it was the fastest method of all (119 vs 188 s). LoRA-qv's 34–36% per-step saving is therefore an upper bound on its real saving, as H9 predicted. Near FT's best accuracy, the cheaper configuration often does not get there at all.

**Table 6. Training GPU-seconds to first reach a target development accuracy** (fraction of FT's mean best; median over the seeds that reached it, with the number that did; "–" = no seed reached it within the budget).

| Method | SST-2 97% | SST-2 99% | MRPC 97% | MRPC 99% | RTE 97% | RTE 99% |
| --- | --- | --- | --- | --- | --- | --- |
| Full FT | 76 (3/3) | 155 (3/3) | 103 (3/3) | 141 (2/3) | 114 (3/3) | 188 (2/3) |
| LoRA-qv | 69 (3/3) | 149 (1/3) | 68 (3/3) | 124 (1/3) | 148 (1/3) | – (0/3) |
| LoRA-all | 149 (3/3) | 244 (2/3) | 136 (3/3) | 229 (3/3) | 91 (3/3) | 119 (3/3) |
| BitFit | 130 (3/3) | – (0/3) | 72 (3/3) | 110 (1/3) | 245 (1/3) | – (0/3) |

### 3.3 Ablations: learning rate, rank, placement and data size

**LoRA's best learning rate was 10–100 times FT's, and on the smallest task its usable range is narrow** (Fig. 3, all 60 tuning runs). The chosen rates were 50× FT's on SST-2 for both LoRA configurations, 100× (LoRA-qv) and 10× (LoRA-all) on MRPC, and 15× on RTE. This is at or above the roughly tenfold ratio reported for large language models \[5\].

**Small data makes the window sharp.** On RTE, LoRA-all falls from 78.8% development accuracy at 3 × 10⁻⁴ to 50.0%, chance level, at 1 × 10⁻³, and BitFit collapses the same way at 3 × 10⁻³. FT shows the same shape at its own scale (79.6% at 2 × 10⁻⁵, 65.2% at 5 × 10⁻⁵). On SST-2, every curve still rises at the top of its grid, consistent with single-epoch tuning favouring large steps.

**The two LoRA configurations want different rates.** On MRPC, LoRA-qv improves up to the largest rate tried, while LoRA-all is best at the smallest and declines steadily above it. LoRA-all adapts 4.5 times as many parameters across six matrices per layer, and a smaller step suits it. One learning rate shared across LoRA configurations, as is common, would therefore have favoured one of them by design. Both optima also sit on a grid edge, so the true best rates may lie outside the range tested (Section 4.2).

&#91;image: Fig. 3: development accuracy against learning rate\]

**Fig. 3. Best development accuracy against learning rate for every method and task (seed 0, 60 runs).** LoRA's optimum lies one to two orders of magnitude above FT's; on RTE, too-high rates send LoRA-all and BitFit to chance (50%), and on MRPC the two LoRA configurations peak at opposite ends of the same grid.

**Rank (A1).** On MRPC, raising LoRA-qv's rank from 1 to 8 adds 1.8 points (Table 7) for eight times the parameters. At r = 64, accuracy fell to 74.0 ± 8.0, with the two seeds 11 points apart. Holding α = 2r keeps the update's scale fixed (Section 2.3), but the learning rate was tuned at r = 8. At that step size, 64 times more adapter parameters appear to destabilise training. The evidence fits H5's saturation by r ≈ 8, but the r = 64 result reflects tuning more than capacity. Section 3.4 tests capacity directly.

**Placement (A2).** At a matched budget, LoRA on the feed-forward layers only (r = 3, 276,480 parameters) reached 86.4 ± 0.5 on MRPC, 1.7 points below LoRA-qv on the same seeds (88.1). On this encoder and task, attention placement is the better use of the budget. H10, drawn from 7B generative models \[5\], does not transfer.

**Data size (A3).** On SST-2 subsets, LoRA-qv and FT stayed within 0.6 points of each other at every size: −0.3 at 500 examples, +0.5 at 4,000, and −0.6 on the full set (Table 7, seed 0). Single seeds cannot resolve differences this small. Between 500 and 65,000 examples, we find no sign that the gap depends on data size (H7).

**Table 7. Ablations** (test accuracy, %; mean ± standard deviation where two or more seeds ran).

| Ablation | Task | Configuration | Params (excl. head) | Test acc | Seeds |
| --- | --- | --- | --- | --- | --- |
| A1 rank | MRPC | LoRA-qv, r = 1 | 36,864 | 86.6 ± 0.5 | 2 |
| A1 rank | MRPC | LoRA-qv, r = 8 | 294,912 | 88.4 ± 0.8 | 3 |
| A1 rank | MRPC | LoRA-qv, r = 64 | 2,359,296 | 74.0 ± 8.0 | 2 |
| A2 placement | MRPC | FFN-only LoRA, r = 3 | 276,480 | 86.4 ± 0.5 | 2 |
| A2 placement | MRPC | LoRA-qv, r = 8 (same seeds) | 294,912 | 88.1 | 2 |
| A3 data | SST-2 | 500 examples: FT / LoRA-qv | – | 89.2 / 88.9 | 1 |
| A3 data | SST-2 | 4,000 examples: FT / LoRA-qv | – | 91.5 / 92.0 | 1 |
| A3 data | SST-2 | 65,349 examples: FT / LoRA-qv | – | 94.0 / 93.5 | 1 |

### 3.4 Capacity or optimisation?

**A rank-8 version of FT's own update keeps 98–101% of FT's accuracy, so rank is not what holds LoRA back** (Fig. 4). We truncated the FT updates of seeds 1 and 2 to rank r in all 72 encoder matrices (Eq. 10) and averaged their test accuracy. On SST-2, rank 4 keeps 99.3% of the untruncated accuracy (93.2 vs 93.9). On MRPC, rank 4 already matches the full update (88.6 vs 88.5), and rank 8 exceeds it (89.1). On RTE, rank 8 keeps 98.1% (74.9 vs 76.4), and rank 16 or more exceeds the full update (77.4). H8 holds on every task, with rank 64 keeping at least 99.5%. Truncation sometimes improves accuracy, which suggests the discarded directions carry noise as well as signal. Rank 1, by contrast, costs 2.5–6.6 points.

&#91;image: Fig. 4: accuracy of the truncated FT update against rank\]

**Fig. 4. Test accuracy of FT's update truncated to rank r in all 72 encoder matrices (mean of FT seeds 1 and 2); the dashed line is the untruncated FT model.** Rank 4–8 recovers almost all of FT's accuracy on every task, and on MRPC and RTE moderate truncation slightly improves it.

**LoRA finds a rank-8 solution of about the same quality.** LoRA-qv at r = 8 reached 93.5 on SST-2, 88.4 on MRPC and 76.3 on RTE. The rank-8 oracle reached 93.2, 89.1 and 74.9. A good rank-8 solution therefore exists, and LoRA comes close to it while adapting only 24 of the 72 matrices that the oracle modifies. LoRA's remaining gap to FT is small relative to seed noise, and it cannot be attributed to rank.

**The updates differ in structure even where accuracy agrees** (Table 8). FT's updates to Wq and Wv have a median stable rank of 7–9, yet reaching 90% of their spectral energy takes 148–175 of 768 directions, and the top eight directions hold only 35–41% of the energy. FT's update is thus a few dominant directions on top of a long, spread-out tail, which truncation can discard at little cost. LoRA's merged updates are even more concentrated than their rank allows: median stable rank 1.1–1.2, with 90% of the energy in one or two of their eight directions. Intruder dimensions appear only in LoRA. At ε = 0.5, no FT matrix had any, while LoRA-qv averaged 0.17–0.85 per matrix. This replicates Shuttleworth et al.'s finding \[4\] on a smaller encoder and supports H6. LoRA reaches similar accuracy along new directions that the pretrained weights did not contain, whereas FT mostly reweights existing ones.

**Table 8. Structure of the learned updates to Wq and Wv** (FT: seeds 1 and 2, 48 matrices per task; LoRA-qv: merged adapters, 48 matrices per task, 144 on MRPC including the rank-ablation adapters).

| Update | Task | Median stable rank | Median rank for 90% energy | Energy in top 8 | Intruders per matrix (ε = 0.3 / 0.5 / 0.7) |
| --- | --- | --- | --- | --- | --- |
| FT | SST-2 | 7.2 | 171.5 | 0.38 | 0 / 0 / 0 |
| FT | MRPC | 7.3 | 147.5 | 0.41 | 0 / 0 / 0 |
| FT | RTE | 8.7 | 175 | 0.35 | 0 / 0 / 0 |
| LoRA-qv | SST-2 | 1.2 | 2 | 1.00 | 0.63 / 0.85 / 1.44 |
| LoRA-qv | MRPC | 1.1 | 1 | 1.00 | 0.56 / 0.83 / 1.48 |
| LoRA-qv | RTE | 1.2 | 2 | 1.00 | 0.08 / 0.17 / 0.67 |

### 3.5 Trade-offs and synthesis

**Whether LoRA is "comparable" depends on which cost is counted and on how close counts as comparable** (Table 9). Its storage saving is unconditional. Its memory saving is large but shrinks with batch size. Its accuracy is within a point of FT on every task. Its compute saving is real per step only for the attention-only configuration, and near FT's best accuracy that configuration rarely gets there at all. Table 10 scores the pre-declared hypotheses.

**Table 9. Synthesis: LoRA relative to full FT** (accuracy for the better LoRA configuration; other ranges cover LoRA-qv and LoRA-all).

| Setting | Accuracy vs FT | Eq. 6 verdict | Peak memory | Time per step | Runs reaching 99% of FT (qv / all / FT) | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- |
| SST-2 (65k examples) | −0.3 (LoRA-all) | equivalent | −28 to −46% | −34% (qv), +9% (all) | 1/3, 2/3, 3/3 | 3.4–7.3 MiB vs 476 MiB |
| MRPC (3.3k) | −0.2 (LoRA-qv) | inconclusive | −35 to −50% | −36% (qv), +6% (all) | 1/3, 3/3, 2/3 | same |
| RTE (2.2k) | +0.8 (LoRA-all) | inconclusive | −14 to −40% | −35% (qv), +7% (all) | 0/3, 3/3, 2/3 | same |

**Table 10. Pre-declared hypotheses and outcomes.**

| Hypothesis | Outcome | Evidence |
| --- | --- | --- |
| H1 LoRA equivalent to FT on SST-2 and MRPC | Partly supported | Equivalent on SST-2 (borderline after Holm correction); inconclusive on MRPC |
| H2 On RTE, LoRA non-inferior with lower variance | Undecided | Intervals too wide; LoRA's seed spread lower (SD 0.6–0.8 vs 1.9) but untestable with three seeds |
| H3 Memory saving far below the parameter cut, shrinking with b·L | Supported | 34–50% saving vs >99% fewer trainable parameters; LoRA-qv 46% → 34%, LoRA-all 29% → 0% from batch 16 to 64 |
| H4 Per-step time saving below \~30% | Mixed | 34–36% in training runs; 15–21% at batch 32–64 in profiling |
| H5 Accuracy saturates by r ≈ 4–8 | Consistent | +1.8 points from r = 1 to 8; truncation oracle saturates at r = 4–8; r = 64 unstable at the tuned learning rate |
| H6 FT update of high effective rank; intruder dimensions only in LoRA | Supported | FT needs 148–175 directions for 90% energy and has no intruders; LoRA-qv 0.17–0.85 per matrix |
| H7 LoRA–FT gap depends on data size | Not supported | Gap within ±0.6 points from 500 to 65k examples, no trend (single seed) |
| H8 Rank ≤ 64 truncation keeps ≥ 99% of FT accuracy | Supported | ≥ 99.5% at r = 64; 98–101% already at r = 8 |
| H9 To-target saving smaller than per-step saving | Supported | LoRA-qv 9% faster to 97% on SST-2; reached 99% in 2 of 9 runs |
| H10 FFN-only LoRA ≥ attention-only at matched budget | Not supported | 1.7 points lower on MRPC |

**Practical reading.** If GPU memory or per-task storage is the constraint, LoRA-qv is the clear choice. It cuts training memory by up to half at small batch sizes, shrinks checkpoints by two orders of magnitude, and costs under a point of accuracy. It rarely reaches FT's best accuracy, however. If that last point matters, LoRA-all reached 99% of FT's accuracy in eight of nine runs, but it costs FT's step time and, at batch 64, FT's memory. Throughout, the simplest baseline, BitFit, does about as well as LoRA. The memory argument for LoRA weakens as batches and sequences grow, because activations, not parameters, then dominate memory.

## 4 Conclusion

### 4.1 Conclusion

Can LoRA match full fine-tuning while reducing computational requirements? For RoBERTa-base on GLUE, largely, but less cheaply than its parameter count suggests. Over three paired seeds, LoRA is within a point of FT on every task and statistically equivalent on SST-2. On the two small tasks, three seeds cannot decide equivalence either way. The storage saving is large and unconditional: checkpoints are 140 times smaller. The memory saving is large at small batch sizes (40–50% for LoRA-qv) but shrinks as activations grow, and vanishes for LoRA-all at batch 64. The compute saving is bounded. LoRA-qv's 34–36% per-step saving matches a simple two-thirds bound, LoRA-all is slower per step than FT, and near FT's best accuracy the cheaper configuration rarely arrives at all. Counting trainable parameters, the most common efficiency measure, overstates every one of these savings.

The gap that remains is not one of capacity. A rank-8 truncation of FT's own update keeps 98–101% of its accuracy, and LoRA trained at rank 8 comes close to that oracle. Yet LoRA's updates are structured differently: nearly rank-one in practice, and carrying intruder dimensions that FT's updates never show. LoRA and FT reach similar accuracy by different routes, so equal accuracy on one task is weaker evidence of equivalent models than it appears.

### 4.2 Limitations and failure cases

**Scale and scope.** All results come from one 125M-parameter encoder on three English classification tasks. The evidence that LoRA lags FT comes mostly from 7B-scale generative models trained on large corpora \[3, 5\], a regime this study does not reach.

**Statistical power.** Three seeds per method and test sets of 277–872 examples give wide intervals: on RTE, one example is worth 0.36 points, and the equivalence intervals span about ±4 points. The *inconclusive* verdicts on MRPC and RTE mean the experiment could not decide, not that the methods differ. The ablations use one or two seeds per new configuration and are indicative only.

**Tuning.** Seven of fifteen chosen learning rates sat on the edge of their grid, and SST-2 was tuned and trained for a single epoch. A planned second tuning round, which re-tunes SST-2 at three epochs and extends each edge by one step, was not run before the deadline. The best settings for some methods may lie outside the range we tried, which most likely favours whichever method needs the more extreme learning rate. Seed 0 is used for both tuning and reporting, a small optimistic bias shared by all methods.

**Measurement.** Memory and time were profiled on one GPU type (Tesla T4) with fixed-shape batches. Absolute numbers, and possibly the ranking of step times, change on other hardware. The truncation oracle truncates each matrix independently, so it is a lower bound on what a jointly chosen rank-r update could achieve.

**Failure cases.** Too-high learning rates make small-data training collapse. On RTE, LoRA-all at 1 × 10⁻³ and BitFit at 3 × 10⁻³ never left 50% development accuracy, and FT at 5 × 10⁻⁵ fell to 65%, against 80% at 2 × 10⁻⁵. LoRA-qv at r = 64, trained at the rate tuned for r = 8, was unstable on MRPC, with its two seeds 11 points apart. LoRA's usable learning-rate window is narrow on small data, and a rate shared across methods or ranks would have produced very different conclusions. In the pilot, same-seed runs were also not reproducible (FT on RTE: 74.4 vs 75.5) until deterministic cuBLAS settings were enforced before CUDA initialised.

### 4.3 Future work

The natural next steps are five or more seeds, to decide equivalence on the small tasks. Further steps are the planned second tuning round, a rank grid with the learning rate re-tuned per rank, and a generative model at the 0.5–1B scale. Variants that change LoRA's scaling or parameterisation, such as rsLoRA \[17\] and DoRA \[16\], fit the truncation-oracle analysis directly: they can be judged by how close they come to the rank-r oracle.

## References (working numbering)

Numbers follow the blueprint's reference set so the ledger and draft line up. Renumber by order of first citation, or alphabetically as in the sample, when the full paper is assembled.

1. Hu, E.J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., Chen, W.: LoRA: Low-rank adaptation of large language models. In: ICLR (2022). [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
2. Aghajanyan, A., Gupta, S., Zettlemoyer, L.: Intrinsic dimensionality explains the effectiveness of language model fine-tuning. In: ACL (2021). [arXiv:2012.13255](https://arxiv.org/abs/2012.13255)
3. Biderman, D., et al.: LoRA learns less and forgets less. Transactions on Machine Learning Research (2024). [arXiv:2405.09673](https://arxiv.org/abs/2405.09673)
4. Shuttleworth, R., Andreas, J., Torralba, A., Sharma, P.: LoRA vs full fine-tuning: An illusion of equivalence. In: NeurIPS (2025). [arXiv:2410.21228](https://arxiv.org/abs/2410.21228)
5. Schulman, J., Thinking Machines Lab: LoRA without regret. Thinking Machines Lab: Connectionism (2025). [thinkingmachines.ai/blog/lora](https://thinkingmachines.ai/blog/lora/)
6. Ben Zaken, E., Ravfogel, S., Goldberg, Y.: BitFit: Simple parameter-efficient fine-tuning for transformer-based masked language-models. In: ACL (2022). [arXiv:2106.10199](https://arxiv.org/abs/2106.10199)
7. Liu, Y., et al.: RoBERTa: A robustly optimized BERT pretraining approach. arXiv preprint (2019). [arXiv:1907.11692](https://arxiv.org/abs/1907.11692)
8. Wang, A., Singh, A., Michael, J., Hill, F., Levy, O., Bowman, S.R.: GLUE: A multi-task benchmark and analysis platform for natural language understanding. In: ICLR (2019). [arXiv:1804.07461](https://arxiv.org/abs/1804.07461)
9. Houlsby, N., et al.: Parameter-efficient transfer learning for NLP. In: ICML (2019). [arXiv:1902.00751](https://arxiv.org/abs/1902.00751)
10. Li, X.L., Liang, P.: Prefix-tuning: Optimizing continuous prompts for generation. In: ACL (2021). [arXiv:2101.00190](https://arxiv.org/abs/2101.00190)
11. Lester, B., Al-Rfou, R., Constant, N.: The power of scale for parameter-efficient prompt tuning. In: EMNLP (2021). [arXiv:2104.08691](https://arxiv.org/abs/2104.08691)
12. He, J., Zhou, C., Ma, X., Berg-Kirkpatrick, T., Neubig, G.: Towards a unified view of parameter-efficient transfer learning. In: ICLR (2022). [arXiv:2110.04366](https://arxiv.org/abs/2110.04366)
13. Li, C., Farkhoor, H., Liu, R., Yosinski, J.: Measuring the intrinsic dimension of objective landscapes. In: ICLR (2018). [arXiv:1804.08838](https://arxiv.org/abs/1804.08838)
14. Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L.: QLoRA: Efficient finetuning of quantized LLMs. In: NeurIPS (2023). [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
15. Zhang, Q., et al.: Adaptive budget allocation for parameter-efficient fine-tuning (AdaLoRA). In: ICLR (2023). [arXiv:2303.10512](https://arxiv.org/abs/2303.10512)
16. Liu, S.Y., et al.: DoRA: Weight-decomposed low-rank adaptation. In: ICML (2024). [arXiv:2402.09353](https://arxiv.org/abs/2402.09353)
17. Kalajdzievski, D.: A rank stabilization scaling factor for fine-tuning with LoRA. arXiv preprint (2023). [arXiv:2312.03732](https://arxiv.org/abs/2312.03732)
18. Mangrulkar, S., Gugger, S., Debut, L., Belkada, Y., Paul, S., Bossan, B.: PEFT: State-of-the-art parameter-efficient fine-tuning methods. GitHub (2022). [github.com/huggingface/peft](https://github.com/huggingface/peft)
19. *(To add for Section 2)* Schuirmann, D.J.: A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. Journal of Pharmacokinetics and Biopharmaceutics 15(6), 657–680 (1987)

Venues for \[3\]–\[5\] were checked against the papers or their listings; the rest are from standard citations and should be confirmed against each paper's own page before submission.

What each reference is cited for, with exact locators: Citation ledger
