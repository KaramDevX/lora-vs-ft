"""Offline checks on the real roberta-base architecture (random weights, no download):
parameter counts per method / A2 variant, and identical head init across methods (paired design)."""
import sys, warnings
sys.path.insert(0, "src")
warnings.filterwarnings("ignore")
import torch
from transformers import RobertaConfig, RobertaForSequenceClassification
import methods
from common import seed_everything

cfg = RobertaConfig(vocab_size=50265, max_position_embeddings=514, type_vocab_size=1, num_labels=2,
                    pad_token_id=1, bos_token_id=0, eos_token_id=2)
methods.base_model = lambda name, nl, debug_tiny=False: RobertaForSequenceClassification(cfg)

rows, heads = [], {}
variants = [("ft", None), ("bitfit", None), ("head_only", None),
            ("lora_qv", dict(targets="qv", r=8, alpha=16)), ("lora_all", dict(targets="all", r=8, alpha=16)),
            ("lora_q_r16", dict(targets="q", r=16, alpha=32)), ("lora_v_r16", dict(targets="v", r=16, alpha=32)),
            ("lora_qkvo_r4", dict(targets="qkvo", r=4, alpha=8)), ("lora_ffn_r3", dict(targets="ffn", r=3, alpha=6))]
for name, lora in variants:
    seed_everything(0)
    m, info = methods.build("lora" if lora else name, "roberta-base", 2, lora=lora)
    sd = {n: p for n, p in m.named_parameters() if "classifier" in n and "original_module" not in n}
    heads[name] = torch.cat([p.detach().flatten() for _, p in sorted(sd.items())])
    rows.append((name, info))
print(f"{'method':14s} {'total':>12s} {'trainable':>11s} {'excl_head':>10s} {'adapter':>9s} {'%excl_head':>10s}")
for name, i in rows:
    print(f"{name:14s} {i['params_total']:12,d} {i['params_trainable']:11,d} {i['params_trainable_excl_head']:10,d} "
          f"{i['params_lora_adapter']:9,d} {i['trainable_excl_head_pct']:10.3f}")
ref = heads["ft"]
print("head init identical across methods:", all(torch.equal(ref, h) for h in heads.values()))
assert dict(rows)["lora_qv"]["params_lora_adapter"] == 294_912
