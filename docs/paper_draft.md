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

## 2 Research Question and Methodology (placeholder)

Drafted after the pilot. These statements are already fixed by the literature check and must appear:

- **2.2 Initialisation (vs Hu et al.):** every run, including MRPC and RTE, starts from pretrained `roberta-base`, not from an MNLI-adapted checkpoint as in Hu et al.'s standard GLUE setting \[1, App. D.1\]. Our RTE numbers are therefore expected to sit below their 86.6, and Table 2 compares against their numbers with this caveat.
- **2.3 Scaling factor:** we set α = 2r (α = 16 at r = 8; α/r = 2 in every rank ablation), not Hu et al.'s α = 8 \[1, Table 9\]. Reason: Biderman et al. recommend α = 2r \[3, §4.7\], and Shuttleworth et al. find that α = 2r yields fewer intruder dimensions and better generalisation than a fixed α = 8 \[4, §4\]. A fixed α/r also keeps the update scale constant across ranks, so the rank ablation does not change the effective learning rate.
- **2.3 Other departures from Hu et al.:** dev set carved from training data (they select on validation); max length 128/256 (theirs 512); batch 32/16/16 for SST-2/MRPC/RTE (theirs 16/16/32); 3–20 epochs (theirs 30–80). One sentence each, with the reason.
- **2.2 LoRA configurations:** LoRA-qv (M2) replicates Hu et al. and adapts attention only. Because Schulman et al. find attention-only LoRA clearly trails MLP-only LoRA \[5\], the main comparison also reports LoRA-all (M3), and the matched-budget module ablation (A2) includes an FFN-only arm as a direct test. The answer to the research question rests on the better LoRA configuration; LoRA-qv is reported as the replication.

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
