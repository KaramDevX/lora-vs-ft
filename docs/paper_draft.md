# LoRA vs full fine-tuning — paper draft

Dec 14, 2026 · @Karam

## 1 Introduction and Background

### 1.1 Introduction (placeholder — written after the main results, \~500 words)

- **Context:** fine-tuning pretrained transformers is the default way to adapt them; full fine-tuning is costly in memory, compute and storage.
- **Promise:** PEFT, and LoRA in particular, claims comparable quality at a fraction of the cost.
- **Gap:** the evidence is conditional (model scale, data size, task), usually from single runs, and efficiency is usually reported as trainable-parameter counts or per-step cost.
- **This study:** a controlled comparison of LoRA and full fine-tuning on RoBERTa-base across three GLUE tasks, with a pre-declared equivalence margin, measured efficiency, a rank-truncation oracle and time-to-target costing.
- **Contributions:** (1) a controlled LoRA-vs-FT comparison with equivalence testing; (2) a measured, decomposed efficiency profile, per step and to a target accuracy; (3) ablations plus truncation and spectral analyses that separate capacity from optimisation.
- **Headline result:** one sentence with the accuracy verdict and the time-to-target saving (filled from Table 2 and Fig. 4).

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

![Fig. 1: LoRA trains two small factors beside a frozen weight, then merges them](fig1_lora.png)

**Fig. 1. LoRA reparameterisation and merge.** During training (left), W₀ is frozen and only the low-rank factors A and B receive gradients, yet every input still passes through W₀. For inference (right), the scaled product (α/r)BA is folded into W₀, so the deployed layer keeps its original shape and adds no latency.

### 1.3 Evidence on LoRA vs full fine-tuning

Hu et al. \[1\] report that LoRA matches or exceeds FT on GLUE with RoBERTa and DeBERTa, and on GPT-3 175B cuts training memory from 1.2 TB to 350 GB. Their RoBERTa-base LoRA runs on MRPC and RTE, however, start from an MNLI-adapted checkpoint (App. D.1), so the RTE gap over FT is not a like-for-like comparison. Later work makes the picture conditional. On Llama-2-7B for code and mathematics, LoRA underperforms FT, especially in continued pretraining, yet forgets less of the source domain, while FT learns perturbations of 10–100× higher rank \[3\]. Shuttleworth et al. \[4\] find that equal accuracy can hide structurally different solutions: LoRA introduces high-ranking "intruder dimensions" that FT does not, and these track forgetting. Schulman et al. \[5\] report that LoRA matches FT on small-to-medium instruction and reasoning datasets when applied to all layers (attention-only LoRA clearly trails MLP-only LoRA) with a learning rate about 10× higher, but falls behind once the data exceed its capacity. Most of this evidence comes from 7B-scale models and single runs; we ask whether the same conditions appear in a small, fully controlled setting with measured costs, several seeds and an equivalence test.

Several variants address LoRA's limits: QLoRA \[14\] quantises the frozen base model to 4 bits, AdaLoRA \[15\] allocates rank adaptively across matrices, DoRA \[16\] trains magnitude and direction separately, and rsLoRA \[17\] argues that scaling by α/√r rather than α/r stabilises training at high rank. The scaling rule matters for our rank ablation: we hold α/r = 2 fixed, following the α = 2r recommendation of \[3,4\], and flag this choice.

## 2 Research Question and Methodology

This section fixes what counts as an answer before any result is seen. Section 2.1 states the research question, the equivalence criterion and the hypotheses. Sections 2.2 and 2.3 describe the model, data, methods and training protocol. Section 2.4 defines how computational cost is measured, and Section 2.5 the analyses used to explain the results.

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

**Ablations.** *A1 (rank):* LoRA-qv with r ∈ {1, 2, 4, 8, 16, 64} on MRPC and RTE. *A2 (placement at a fixed budget):* about 0.28–0.30M adapter parameters spent on Wq alone (r = 16), Wv alone (r = 16), Wq + Wv (r = 8), all four attention matrices (r = 4), or the feed-forward layers only (r = 3, 276,480 parameters). *A3 (data size):* FT, LoRA-qv and BitFit on nested, stratified SST-2 subsets of 500, 2k, 8k and 32k examples plus the full set, each trained for at least 1,000 steps. A1 and A2 use three seeds per configuration.

### 2.3 Training and tuning protocol

**Shared settings.** Every method uses AdamW (β = 0.9, 0.999), a linear schedule with 6% warm-up, gradient clipping at 1.0, model dropout 0.1 and fp16 mixed precision with fp32 master weights. Weight decay of 0.01 applies to all trainable weights except biases and LayerNorm parameters, the same rule for every method. Batch size is 32 for SST-2 and 16 for MRPC and RTE, and training runs for 3 epochs on SST-2 and 20 on MRPC and RTE. The long budget on the small tasks allows for LoRA's slower convergence; Hu et al. trained for 30–80 epochs \[1, Table 9\]. The development set is evaluated every 200 steps on SST-2 and every half epoch on the other tasks, and the checkpoint with the best development accuracy is the one tested.

**LoRA settings.** We set α = 2r (α = 16 at r = 8), with LoRA dropout 0.1, Gaussian A and zero B. This departs from Hu et al.'s α = 8 \[1, Table 9\] for two reasons. Biderman et al. recommend α = 2r \[3, §4.7\], and Shuttleworth et al. find that it produces fewer intruder dimensions and better generalisation than a fixed α = 8 \[4, §4\]. Holding α/r constant also keeps the update's scale fixed across ranks, so the rank ablation does not silently change the effective learning rate.

**Equal tuning.** LoRA's best learning rate is roughly ten times FT's \[5\], so a shared rate would handicap one method. Each method instead receives its own grid of four learning rates, all selected on the development set with seed 0: FT {1, 2, 3, 5}×10⁻⁵; LoRA {1, 3, 5, 10}×10⁻⁴; BitFit {1, 5, 10, 30}×10⁻⁴; head-only {1, 5, 10, 50}×10⁻⁴. Ties go to the smaller rate.

**Seeds.** We run three seeds on SST-2 and five on MRPC and RTE. The seed is set before the model is built, so the classifier head starts identically for every method. cuBLAS and cuDNN run in deterministic mode. Seed 0 is used both for tuning and for reporting, a small optimistic bias we note in Section 4.

### 2.4 Efficiency measurement

Accuracy comes from the training runs; cost comes from separate profiling runs with fixed-shape batches, because real batches vary in length and would add noise. All profiling runs on one GPU type, an NVIDIA Tesla T4 (15 GB) on Kaggle, with Python 3.13, PyTorch 2.11, Transformers 5.20, PEFT 0.21 and Datasets 4.8. For each method we profile batch sizes {8, 16, 32, 64} and sequence lengths {128, 256}, three repeats each. Running out of memory is recorded as a result.

**Memory.** We record peak allocated memory and split it into weights, forward activations, gradients and optimizer state by reading allocated memory after loading, after the first forward pass, after the first backward pass and after the first optimizer step. With P parameters, Pₜ of them trainable, and Adam in mixed precision, the expected peak is

```latex
M_{\mathrm{FT}} \approx 16P + A(b, L), \qquad M_{\mathrm{LoRA}} \approx 4P + 16P_t + A'(b, L), \tag{8}
```

where A is activation memory at batch size b and length L. For RoBERTa-base the parameter-dependent terms are about 2.0 GB and 0.5 GB, so LoRA's saving is bounded by optimizer state while activations grow with b·L.

**Time and energy.** After 20 warm-up steps we time 300 optimizer steps with CUDA events and report the median, split into forward pass, backward pass and optimizer step. GPU power is sampled at 10 Hz and integrated to joules. FT's backward pass computes activation and weight gradients (about 4PT FLOPs for T tokens); LoRA still needs the activation gradients but almost no weight gradients, which bounds its saving:

```latex
\frac{C_{\mathrm{LoRA}}}{C_{\mathrm{FT}}} \approx \frac{2PT + 2PT}{2PT + 4PT} = \frac{2}{3}. \tag{9}
```

**Time to target.** Per-step cost ignores how many steps a method needs. We therefore also report the compute needed to first reach a target development accuracy: 99% of FT's mean best development accuracy (97% as a secondary target). Cost is counted as steps × the profiled median step time on the T4, so it stays comparable across machines. Runs that never reach the target are reported as such.

**Deployment.** We measure inference latency at batch sizes 1 and 32 (median of 100 passes) for FT, unmerged LoRA and merged LoRA, check that merging changes no output beyond numerical precision, and record checkpoint size on disk.

### 2.5 Analysis methods

**Statistics.** Besides TOST (Eq. 6), we run Welch's t-test as an unpaired check, Levene's test for the variance claim in H2, and McNemar's test on per-example predictions to see whether the methods make different errors. The three task-level comparisons are Holm-corrected.

**Capacity or optimisation.** To ask whether a good rank-r solution exists, we truncate each FT update to its best rank-r approximation (Eckart–Young):

```latex
\Delta W_r = U_r \Sigma_r V_r^{\top}, \qquad \Delta W = W_{\mathrm{FT}} - W_0 = U \Sigma V^{\top}. \tag{10}
```

*Oracle-all* applies ΔW\_r to all 72 encoder matrices; *oracle-qv* applies it to Wq and Wv only, with the classifier head re-fitted. If the oracle holds FT accuracy at rank r but LoRA trained at that rank does not, the gap is one of optimisation rather than capacity.

**Structure of the updates.** For Wq and Wv in each layer we report the stable rank of the FT update, ‖ΔW‖²\_F / ‖ΔW‖²₂, the subspace similarity between LoRA adapters of rank 8 and 64 \[1, §7\], and the number of intruder dimensions: singular vectors among the top ten of the tuned matrix whose highest cosine similarity to any pretrained singular vector falls below ε ∈ {0.3, 0.5, 0.7} \[4\].

**Failure cases.** We count runs that end within two points of the majority baseline, and read 15 examples each that only FT or only LoRA gets right.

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
