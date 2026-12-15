"""Model construction for M1-M5 and LoRA module variants (Stage 3.3, A1, A2, A5)."""
from __future__ import annotations

import torch
from transformers import AutoModelForSequenceClassification, RobertaConfig, RobertaForSequenceClassification

# Regexes over RoBERTa module names. Anchored to encoder layers so the classifier's own
# `dense` layer is never adapted (it is trained in full as a head instead).
_L = r".*encoder\.layer\.\d+\."
TARGETS = {
    "q": _L + r"attention\.self\.query$",
    "v": _L + r"attention\.self\.value$",
    "qv": _L + r"attention\.self\.(query|value)$",
    "qkvo": _L + r"(attention\.self\.(query|key|value)|attention\.output\.dense)$",
    "ffn": _L + r"(intermediate\.dense|output\.dense)$",
    "all": _L + r"(attention\.self\.(query|key|value)|attention\.output\.dense|intermediate\.dense|output\.dense)$",
}

HEAD_KEY = "classifier"


def tiny_config(num_labels: int) -> RobertaConfig:
    """Debug-only model: same module names as roberta-base, ~100x smaller, random init."""
    return RobertaConfig(vocab_size=128, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                         intermediate_size=128, max_position_embeddings=160, num_labels=num_labels,
                         pad_token_id=1, bos_token_id=0, eos_token_id=2, type_vocab_size=1)


def base_model(model_name: str, num_labels: int, debug_tiny: bool = False):
    if debug_tiny:
        return RobertaForSequenceClassification(tiny_config(num_labels))
    return AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)


def build(method: str, model_name: str, num_labels: int, lora: dict | None = None, debug_tiny: bool = False):
    """Returns (model, info). Seed must already be set by the caller."""
    model = base_model(model_name, num_labels, debug_tiny)
    family = method_family(method)

    if family == "ft":
        pass
    elif family == "bitfit":
        for n, p in model.named_parameters():
            p.requires_grad = n.endswith(".bias") or n.startswith(HEAD_KEY)
    elif family == "head_only":
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith(HEAD_KEY)
    elif family == "lora":
        _disable_peft_torchao()
        from peft import LoraConfig, TaskType, get_peft_model

        lc = LoraConfig(
            task_type=TaskType.SEQ_CLS,           # keeps the classifier head trainable (modules_to_save)
            r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora.get("dropout", 0.1),
            target_modules=TARGETS[lora["targets"]], bias="none",
            use_rslora=bool(lora.get("rslora", False)),
        )
        model = get_peft_model(model, lc)
    else:
        raise ValueError(method)

    return model, param_report(model)


def _disable_peft_torchao() -> None:
    """Kaggle images ship torchao 0.10, which recent peft rejects with an ImportError when it
    checks every layer for torchao quantisation. We never use torchao, so tell peft it is absent."""
    try:
        import peft.import_utils as iu
        import peft.tuners.lora.torchao as lt
        iu.is_torchao_available = lambda: False
        lt.is_torchao_available = lambda: False
    except Exception:
        pass


def method_family(method: str) -> str:
    return "lora" if method.startswith("lora") else method


def param_report(model) -> dict:
    total = trainable = head = adapter = 0
    for n, p in model.named_parameters():
        total += p.numel() if "modules_to_save" not in n else 0   # peft keeps a copy of the head
        if p.requires_grad:
            trainable += p.numel()
            if HEAD_KEY in n:
                head += p.numel()
            if "lora_" in n:
                adapter += p.numel()
    base_total = total - adapter          # percentages are relative to the unmodified model
    return {
        "params_total": total,
        "params_base_model": base_total,
        "params_trainable": trainable,
        "params_trainable_excl_head": trainable - head,
        "params_head": head,
        "params_lora_adapter": adapter,
        "trainable_pct": 100.0 * trainable / base_total,
        "trainable_excl_head_pct": 100.0 * (trainable - head) / base_total,
    }


def trainable_state(model) -> dict:
    """CPU copy of trainable tensors only (cheap for PEFT, full model for FT)."""
    return {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.requires_grad}


def load_trainable_state(model, state: dict) -> None:
    params = dict(model.named_parameters())
    with torch.no_grad():
        for n, t in state.items():
            params[n].copy_(t.to(params[n].device))


def merged_copy(model):
    """LoRA merged into W0 for latency measurement (Stage 5.2). Leaves `model` untouched."""
    import copy
    return copy.deepcopy(model).merge_and_unload()
