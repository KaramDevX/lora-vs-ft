# LoRA vs full fine-tuning — paper draft

Dec 14, 2026 · @Karam

**Abstract.** Low-rank adaptation (LoRA) is widely reported to match full fine-tuning (FT) at a fraction of the cost. Such claims usually rest on trainable-parameter counts and single runs. We test the claim in a controlled setting: RoBERTa-base on three GLUE tasks whose training sets differ in size by a factor of 29, five methods with equal tuning budgets, and costs measured on one GPU type. LoRA matches FT on SST-2 when all layers are adapted and comes within 0.3 points on MRPC, but trails by 1.1–3.2 points on RTE, the smallest task. Its memory and storage savings are large: attention-only LoRA uses 39–50% less training memory, and its checkpoints are 140 times smaller. Its compute saving is bounded. The 33–36% per-step saving matches a two-thirds analytical limit, all-layer LoRA is slower per step than FT, and the compute needed to reach 99% of FT's accuracy is lower only on MRPC. LoRA's best learning rate is 10–100 times FT's, with a narrow usable range on small data, and BitFit, training 0.08% of the parameters, performs about as well as LoRA. Accuracy results come from one seed per method.

## 1 Introduction and Background

### 1.1 Introduction

Adapting a pretrained transformer to a downstream task usually means full fine-tuning (FT): every weight is updated \[7, 8\]. Each task then needs its own copy of the model, and training must hold gradients and optimizer state for all parameters. Parameter-efficient fine-tuning (PEFT) trains a small set of parameters instead. LoRA \[1\], which learns a low-rank update beside each frozen weight matrix, has become the default choice, and Hu et al. report that it matches or exceeds FT on GLUE while training a fraction of a percent of the parameters.

Two gaps make that claim harder to use than it looks. First, later evidence is conditional. LoRA can learn less than FT on large, hard datasets \[3\], can reach equal accuracy through structurally different solutions \[4\], and depends on where it is applied and how it is tuned \[5\]. Second, efficiency is usually reported as trainable-parameter counts or per-step cost. Those say little about the memory a GPU must hold or the compute needed to reach a given accuracy. Comparisons are also often single runs, with no criterion for "comparable" stated in advance.

We ask whether LoRA reaches accuracy comparable to FT while reducing computational requirements, in a small, fully controlled setting. We fine-tune RoBERTa-base on three GLUE tasks whose training sets differ in size by a factor of 29, compare five methods tuned with equal budgets on paired seeds, and decide "comparable" with a pre-declared equivalence margin and the two one-sided tests procedure. Our contributions are:

1. A controlled comparison of LoRA and FT with equivalence testing, reported for both an attention-only and an all-layer LoRA configuration.
2. A measured, decomposed efficiency profile (memory by component, time per step by phase, and compute to reach a target accuracy), set against simple analytical bounds.
3. A learning-rate sensitivity analysis across all five methods, with the protocol and code for the rank, placement and update-structure analyses released for completion.

In short, LoRA's storage and memory savings are large and its accuracy is close on the larger tasks, but its per-step compute saving is bounded at about a third, and to-target compute is not lower in general (Section 3).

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

**LoRA comes within about 1 point of FT on SST-2 and MRPC, but trails it by 1–3 points on RTE** (Table 2). With one seed per method, these are point comparisons; the equivalence test of Eq. 6 needs the additional seeds (Section 3.4).

**Table 2. Test accuracy (%) of each method** (seed 0 at the tuned learning rate). The italic rows are Hu et al.'s reported numbers; † their RTE LoRA run starts from an MNLI-adapted checkpoint.

| Method | Trainable params (excl. head) | SST-2 acc ↑ | MRPC acc ↑ | MRPC F1 ↑ | RTE acc ↑ |
| --- | --- | --- | --- | --- | --- |
| *Hu et al. reported, FT \[1\]* | 125M | 94.8 | 90.2 | – | 78.7 |
| *Hu et al. reported, LoRA \[1\]* | 0.3M | 95.1 | 89.7 | – | 86.6† |
| Full FT | 124.1M (100%) | 94.0 | 89.0 | 92.1 | 78.7 |
| LoRA-qv | 0.29M (0.24%) | 93.5 | 88.7 | 91.8 | 75.5 |
| LoRA-all | 1.33M (1.06%) | 94.0 | 87.8 | 91.2 | 77.6 |
| BitFit | 0.10M (0.08%) | 93.5 | 87.2 | 90.7 | 75.8 |
| Head-only | 0 | 83.1 | 71.3 | 81.3 | 56.3 |

&#91;image: Fig. 2: test accuracy against trainable parameters\]

**Fig. 2. Accuracy against trainable parameters (excluding the head), one panel per task.** LoRA and BitFit sit within about a point of FT on SST-2 and MRPC with 100–1,000 times fewer trainable parameters; on RTE all parameter-efficient methods fall below FT.

**Task performance.** On SST-2, LoRA-all matches FT exactly (94.0) and LoRA-qv is 0.6 points behind. On MRPC, LoRA-qv is within 0.3 points and LoRA-all 1.2 points behind. RTE, the smallest task, shows the largest gap: 3.2 points for LoRA-qv and 1.1 for LoRA-all. Measured by Eq. 7, LoRA recovers 86–100% of the distance between the head-only floor and FT. LoRA-all recovers the most on SST-2 (100%) and RTE (95%), LoRA-qv on MRPC (99%).

**Against Hu et al.** Our FT numbers sit close to the reported ones (94.0 vs 94.8, 89.0 vs 90.2, 78.7 vs 78.7). Our LoRA numbers sit lower, most visibly on RTE (75.5 vs 86.6). Three differences explain much of this: Hu et al. start RTE from an MNLI-adapted checkpoint, train for 30–80 epochs rather than 1–20, and select on the validation set we use for testing.

**The simplest baseline is competitive.** BitFit trains 0.08% of the parameters, ties LoRA-qv on SST-2, trails it by 1.5 points on MRPC and leads it on RTE. At this scale, having few trainable parameters matters more than whether they form a low-rank update.

### 3.2 Computational efficiency

**LoRA-qv saves about 40–50% of training memory and a third of step time; LoRA-all saves less memory and is slower per step than FT** (Table 4). All runs used the same T4 GPU, batch sizes and length limits.

**Table 4. Training cost per method** (peak allocated GPU memory and median training time per optimizer step, from the training runs; change relative to full FT in brackets).

| Method | SST-2 memory (GB) | MRPC memory (GB) | RTE memory (GB) | SST-2 s/step | MRPC s/step | RTE s/step |
| --- | --- | --- | --- | --- | --- | --- |
| Full FT | 2.48 | 2.43 | 3.25 | 0.129 | 0.128 | 0.171 |
| LoRA-qv | 1.34 (−46%) | 1.22 (−50%) | 1.97 (−39%) | 0.086 (−33%) | 0.082 (−36%) | 0.112 (−35%) |
| LoRA-all | 1.78 (−28%) | 1.57 (−35%) | 2.80 (−14%) | 0.149 (+16%) | 0.141 (+10%) | 0.182 (+6%) |
| BitFit | 1.25 | 1.14 | 1.77 | 0.075 | 0.062 | 0.101 |
| Head-only | 0.62 | 0.67 | 0.80 | 0.041 | 0.040 | 0.048 |

**Memory.** A training parameter costs about 16 bytes in mixed precision (Eq. 8), so LoRA's >99% cut in trainable parameters removes almost all gradient and optimizer memory. It cannot touch the weights or the activations. Our profiling at batch 32 and length 128 shows the split directly: FT holds 0.47 GB of weights, 1.72 GB of forward activations, 0.55 GB of gradients and 0.95 GB of Adam state, while LoRA-qv holds the same weights, 1.31 GB of activations and under 0.01 GB of gradients and optimizer state. The saving therefore shrinks as activations grow. RTE has the longest inputs, and there LoRA-all saves only 14%, because its adapters on all six matrices of every layer store extra activations for the backward pass. This supports H3.

**Time.** LoRA-qv's per-step saving of 33–36% sits at the two-thirds compute bound of Eq. 9, which is consistent with H4's expectation of a modest saving. The phase timings explain the split: LoRA-qv's backward pass was 30% faster than FT's and its optimizer step almost free, but its forward pass was 29% slower because of the extra adapter computation. LoRA-all adds that cost to 72 matrices and ends up slower per step than FT on every task, despite training 1% of the parameters. Fewer trainable parameters do not imply faster training.

**Deployment.** A LoRA-qv checkpoint is 3.4 MiB, against 475.5 MiB for FT. Unmerged, LoRA-qv added 36% latency at batch size 1 (31.3 vs 23.0 ms). Merging the adapter into W₀ (Eq. 4) removed nearly all of it (24.6 ms) and changed no output beyond 8 × 10⁻⁸ in the logits.

**Time to target.** Per-step savings do not carry over to the compute needed to reach a given accuracy (Table 5). At 97% of FT's best development accuracy, LoRA-qv got there first on SST-2 and MRPC (69 s vs 78 s; 76 s vs 93 s) but never got there on RTE. At the stricter 99% target, LoRA-qv reached it only on MRPC (109 s vs 197 s for FT). LoRA-all, slower per step, needed more GPU time than FT on SST-2 (268 s vs 155 s) and never reached 99% on RTE. Measured as compute to a target, LoRA is cheaper on MRPC, more expensive or unable on SST-2 and RTE. Its 33% per-step saving is therefore an upper bound on its real saving, as H9 predicted.

**Table 5. Training GPU-seconds to first reach a target development accuracy** (fraction of FT's best; "–" = not reached within the budget; seed 0).

| Method | SST-2 97% | SST-2 99% | MRPC 97% | MRPC 99% | RTE 97% | RTE 99% |
| --- | --- | --- | --- | --- | --- | --- |
| Full FT | 78 | 155 | 93 | 197 | 168 | 216 |
| LoRA-qv | 69 | – | 76 | 109 | – | – |
| LoRA-all | 149 | 268 | 147 | 161 | 89 | – |
| BitFit | 134 | – | 138 | 157 | – | – |

### 3.3 Ablation: learning-rate sensitivity

**LoRA's best learning rate was 10–100 times FT's, and on the smallest task its usable range is narrow** (Fig. 3, all 60 tuning runs). The chosen rates were 50× FT's on SST-2 for both LoRA configurations, 100× (LoRA-qv) and 10× (LoRA-all) on MRPC, and 15× on RTE. This brackets the roughly tenfold ratio reported for large language models \[5\].

**Small data makes the window sharp.** On RTE, LoRA-all falls from 78.8% development accuracy at 3 × 10⁻⁴ to 50.0%, chance level, at 1 × 10⁻³, and BitFit collapses the same way at 3 × 10⁻³. FT shows the same shape at its own scale (79.6% at 2 × 10⁻⁵, 65.2% at 5 × 10⁻⁵). On SST-2, every curve still rises at the top of its grid, consistent with single-epoch tuning favouring large steps.

**The two LoRA configurations want different rates.** On MRPC, LoRA-qv improves up to the largest rate tried, while LoRA-all is best at the smallest and declines steadily above it. LoRA-all adapts 4.5 times as many parameters across six matrices per layer, and a smaller step suits it. One learning rate shared across LoRA configurations, as is common, would therefore have favoured one of them by design. Both optima also sit on a grid edge, so the true best rates may lie outside the range tested (Section 4.2).

&#91;image: Fig. 3: development accuracy against learning rate\]

**Fig. 3. Best development accuracy against learning rate for every method and task (seed 0, 60 runs).** LoRA's optimum lies one to two orders of magnitude above FT's; on RTE, too-high rates send LoRA-all and BitFit to chance (50%), and on MRPC the two LoRA configurations peak at opposite ends of the same grid.

### 3.4 Analyses not completed by the deadline

Seeds 1 and 2 for every method, the rank ablation (r ∈ {1, 64}), the feed-forward placement arm and the data-size points ran in one Kaggle job, followed by the checkpoint analyses (rank-truncation oracle and intruder dimensions). That job had not finished when this version of the paper was due. Consequently, the equivalence test (Eq. 6) could not be applied, and hypotheses H5–H8 and H10 remain untested here. The code for every remaining analysis is in the repository (`src/analysis_gpu.py`, `src/analyze.py`), and its results will be added there when the job finishes.

### 3.5 Trade-offs and synthesis

**Whether LoRA is "comparable" depends on the task's size and on which cost is counted** (Table 6). Its storage saving is unconditional and its memory saving large. Its accuracy holds on the larger tasks, and its compute saving is real only per step.

**Table 6. Synthesis: LoRA relative to full FT** (best LoRA configuration for accuracy; ranges cover LoRA-qv and LoRA-all).

| Setting | Accuracy gap | Peak memory | Time per step | Compute to 99% of FT | Checkpoint |
| --- | --- | --- | --- | --- | --- |
| SST-2 (65k examples) | 0.0 (LoRA-all) | −28 to −46% | −33% (qv), +16% (all) | higher, or not reached | 3.4 MiB vs 476 MiB |
| MRPC (3.3k) | −0.3 (LoRA-qv) | −35 to −50% | −36% (qv), +10% (all) | lower (−45%, qv) | same |
| RTE (2.2k) | −1.1 (LoRA-all) | −14 to −39% | −35% (qv), +6% (all) | not reached | same |

**Practical reading.** If GPU memory or per-task storage is the constraint, LoRA-qv is the clear choice: it halves training memory, shrinks checkpoints by two orders of magnitude, and costs under a point on the two larger tasks. If the last point of accuracy matters, LoRA-all closes most of the remaining gap. It spends that gain on step time, ending slower per step than FT. On the smallest task, neither configuration matches FT, and the simplest baseline, BitFit, does about as well as LoRA throughout.

## 4 Conclusion

### 4.1 Conclusion

Can LoRA match full fine-tuning while reducing computational requirements? For RoBERTa-base on GLUE, partly. Accuracy is close where training data is plentiful: LoRA-all matches FT on SST-2, and LoRA-qv comes within 0.3 points on MRPC. On RTE, the smallest task, the best LoRA trails by 1.1 points. The memory and storage savings are large and unconditional: 39–50% less training memory for LoRA-qv, and checkpoints 140 times smaller. The compute saving is smaller than it looks. LoRA-qv's 33–36% per-step saving matches a simple two-thirds bound, LoRA-all is slower per step than FT, and measured as compute to a target accuracy, LoRA saves only on MRPC. Counting trainable parameters, the most common efficiency measure, overstates all three savings.

### 4.2 Limitations and failure cases

**Scale and scope.** All results come from one 125M-parameter encoder on three English classification tasks. The evidence that LoRA lags FT comes mostly from 7B-scale generative models trained on large corpora \[3, 5\], a regime this study does not reach.

**Statistical power.** The reported accuracies come from one seed per method, and test sets of 277–872 examples are small. A difference under about one point should not be read as a ranking. On RTE, one example is worth 0.36 points. *The pre-declared equivalence test (Eq. 6) awaits the remaining seeds.*

**Tuning.** Seven of fifteen chosen learning rates sat on the edge of their grid, and SST-2 was tuned and trained for a single epoch. A planned second tuning round, which re-tunes SST-2 at three epochs and extends each edge by one step, was not run before the deadline. The best settings for some methods may lie outside the range we tried, which most likely favours whichever method needs the more extreme learning rate. Seed 0 is used for both tuning and reporting, a small optimistic bias shared by all methods.

**Measurement.** Memory and time were profiled on one GPU type (Tesla T4) with fixed-shape batches. Absolute numbers, and possibly the ranking of step times, change on other hardware. The truncation oracle truncates each matrix independently, so it is a lower bound on what a jointly chosen rank-r update could achieve.

**Failure cases.** Too-high learning rates make small-data training collapse. On RTE, LoRA-all at 1 × 10⁻³ and BitFit at 3 × 10⁻³ never left 50% development accuracy. FT at 5 × 10⁻⁵ fell to 65%, against 80% at 2 × 10⁻⁵. LoRA's usable learning-rate window is narrow on small data, and a shared rate across methods would have produced very different conclusions. In the pilot, same-seed runs were also not reproducible (FT on RTE: 74.4 vs 75.5) until deterministic cuBLAS settings were enforced before CUDA initialised. Comparisons of methods within one point on a single run should be read with that noise in mind.

### 4.3 Future work

The natural next steps are the remaining parts of the full protocol (five seeds, the second tuning round, the full rank and placement grids), a generative model at the 0.5–1B scale, and variants that change LoRA's scaling or parameterisation, such as rsLoRA \[17\] and DoRA \[16\].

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
