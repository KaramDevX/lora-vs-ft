"""GLUE loading, the fixed dev carve, nested data-size subsets (Stage 3.2, A3).

Splits: official GLUE validation = our TEST set; DEV is carved from train once with
split_seed and saved to splits/{task}.json, so every method and seed sees the same split.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import SPLITS_DIR, write_json_atomic

GLUE_HUB_ID = "nyu-mll/glue"


# --------------------------------------------------------------------------- splits
def stratified_carve(labels: np.ndarray, dev_size: int, seed: int) -> tuple[list[int], list[int]]:
    """Stratified dev carve. Returns (train_idx, dev_idx) as sorted index lists."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(labels, return_counts=True)
    # dev quota per class proportional to class frequency (largest-remainder rounding)
    raw = counts / counts.sum() * dev_size
    quota = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - quota))[: dev_size - quota.sum()]:
        quota[i] += 1
    dev = []
    for c, q in zip(classes, quota):
        idx = np.flatnonzero(labels == c)
        dev.extend(rng.permutation(idx)[:q].tolist())
    dev_set = set(dev)
    train = [i for i in range(len(labels)) if i not in dev_set]
    return sorted(train), sorted(dev)


def nested_order(labels: np.ndarray, seed: int) -> list[int]:
    """A fixed ordering of positions whose every prefix is (approximately) stratified,
    so subsets of size 500 ⊂ 2k ⊂ 8k ⊂ ... are nested and class-balanced (A3)."""
    rng = np.random.default_rng(seed + 1)
    keys = np.empty(len(labels))
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        perm = rng.permutation(idx)
        # rank within class, normalised -> interleaves classes in proportion
        keys[perm] = (np.arange(len(perm)) + rng.random()) / len(perm)
    return np.argsort(keys, kind="stable").tolist()


def get_split(task: str, train_labels: np.ndarray, dev_size: int, split_seed: int) -> dict:
    path = SPLITS_DIR / f"{task}.json"
    if path.exists():
        split = json.loads(path.read_text())
        if split["n_train_official"] != len(train_labels) or split["dev_size"] != dev_size:
            raise RuntimeError(f"{path} does not match the loaded data; delete it only if you mean to re-split.")
        return split
    train_idx, dev_idx = stratified_carve(train_labels, dev_size, split_seed)
    order = nested_order(train_labels[train_idx], split_seed)  # positions within train_idx
    split = {
        "task": task, "split_seed": split_seed, "dev_size": dev_size,
        "n_train_official": len(train_labels), "train_idx": train_idx, "dev_idx": dev_idx,
        "nested_order": order,
    }
    write_json_atomic(path, split)
    return split


# --------------------------------------------------------------------------- loading
def load_task(task: str, tcfg: dict, model_name: str, split_seed: int,
              train_size: int | None = None, debug_tiny: bool = False) -> dict:
    """Returns dict(train, dev, test) of tokenised datasets + metadata."""
    if debug_tiny:
        return _synthetic(task, tcfg, train_size)

    from datasets import load_dataset
    from transformers import AutoTokenizer

    ds = load_dataset(GLUE_HUB_ID, task)
    tok = AutoTokenizer.from_pretrained(model_name)
    keys = tcfg["text_keys"]

    def encode(batch):
        args = [batch[k] for k in keys]
        enc = tok(*args, truncation=True, max_length=tcfg["max_len"])
        enc["labels"] = batch["label"]
        return enc

    train_labels = np.array(ds["train"]["label"])
    split = get_split(task, train_labels, tcfg["dev_size"], split_seed)
    train_idx = split["train_idx"]
    if train_size is not None:
        order = split["nested_order"][:train_size]
        train_idx = [train_idx[p] for p in order]

    cols = ds["train"].column_names
    out = {
        "train": ds["train"].select(train_idx).map(encode, batched=True, remove_columns=cols),
        "dev": ds["train"].select(split["dev_idx"]).map(encode, batched=True, remove_columns=cols),
        "test": ds["validation"].map(encode, batched=True, remove_columns=ds["validation"].column_names),
        "tokenizer": tok,
        "meta": {
            "hub_id": GLUE_HUB_ID,
            "dataset_fingerprint": ds["train"]._fingerprint,
            "n_train": len(train_idx), "n_dev": len(split["dev_idx"]), "n_test": len(ds["validation"]),
        },
    }
    for k in ("train", "dev", "test"):
        out[k].set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    return out


def length_coverage(task: str, tcfg: dict, model_name: str) -> dict:
    """Pilot check: does max_len cover >= 99% of tokenised training examples?"""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    ds = load_dataset(GLUE_HUB_ID, task)["train"]
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = tok(*[list(ds[k]) for k in tcfg["text_keys"]], truncation=False)   # datasets>=4 returns Column objects
    lens = np.array([len(x) for x in enc["input_ids"]])
    return {
        "task": task, "max_len": tcfg["max_len"],
        "mean_len": float(np.minimum(lens, tcfg["max_len"]).mean()),
        "p50": int(np.percentile(lens, 50)), "p99": int(np.percentile(lens, 99)), "max": int(lens.max()),
        "covered_frac": float((lens <= tcfg["max_len"]).mean()),
        "n_train": len(lens) - tcfg["dev_size"],
    }


def make_loader(dataset, batch_size: int, shuffle: bool, seed: int, pad_id: int = 1) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=g,
                      collate_fn=lambda b: pad_batch(b, pad_id), num_workers=0)


def pad_batch(batch: list[dict], pad_id: int = 1) -> dict:
    """Dynamic padding to the longest sequence in the batch (RoBERTa pad id = 1)."""
    L = max(len(x["input_ids"]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), L), dtype=torch.long)
    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        ids[i, :n] = torch.as_tensor(x["input_ids"])
        mask[i, :n] = 1
    labels = torch.as_tensor([int(x["labels"]) for x in batch])
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


# --------------------------------------------------------------------------- debug data
class _ListDS(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def _synthetic(task: str, tcfg: dict, train_size: int | None) -> dict:
    """Offline debug data: label = whether token 7 appears. Learnable in a few hundred steps,
    so a smoke test shows accuracy rising above chance without any download."""
    rng = np.random.default_rng(0)

    def make(n):
        rows = []
        for _ in range(n):
            L = int(rng.integers(8, 32))
            ids = rng.integers(10, 100, size=L)
            y = int(rng.random() < 0.5)
            if y:
                ids[rng.integers(1, L - 1)] = 7
            ids[0], ids[-1] = 0, 2
            rows.append({"input_ids": ids.tolist(), "labels": y})
        return _ListDS(rows)

    n_train = train_size or 800
    return {"train": make(n_train), "dev": make(200), "test": make(200), "tokenizer": None,
            "meta": {"hub_id": "synthetic", "n_train": n_train, "n_dev": 200, "n_test": 200}}
