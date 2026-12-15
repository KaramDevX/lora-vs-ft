"""One training run = one JSON in results/. Custom loop so every timing is under our control.

Records (Stage 5, 7.9): dev curve with training-only time and tokens at each evaluation,
best-dev checkpoint selection, test metrics read ONCE at that checkpoint, per-example test
logits, parameter counts, peak memory, and the full environment.

Example:
  python src/train.py --family pilot --task rte --method lora_qv --seed 0 --lr 5e-4
  python src/train.py --family pilot --task rte --method ft --seed 0 --lr 2e-5 --debug_tiny --max_steps 50
"""
from __future__ import annotations

import argparse
import time
import traceback

import numpy as np
import torch
from transformers import get_linear_schedule_with_warmup

import data as data_mod
import methods
from common import (CKPT_DIR, PREDS_DIR, ROOT, cuda_sync, device, environment, is_done, load_config,
                    result_path, run_id, run_name, seed_everything, write_json_atomic)


# --------------------------------------------------------------------------- config
def resolve_run_config(args, cfg: dict) -> dict:
    t = cfg["tasks"][args.task]
    base_method = args.base_method or args.method
    mcfg = cfg["methods"].get(base_method, {})
    lora = dict(mcfg.get("lora", {})) if base_method.startswith("lora") else None
    if lora is not None:
        for k in ("targets", "r", "alpha", "rslora"):
            v = getattr(args, k)
            if v is not None:
                lora[k] = v
        if args.r is not None and args.alpha is None:
            lora["alpha"] = 2 * args.r            # hold alpha/r = 2 across ranks (Stage 6.1)
    epochs = args.epochs if args.epochs is not None else t["epochs"]
    return {
        "family": args.family, "task": args.task, "method": args.method, "base_method": base_method,
        "seed": args.seed, "lr": args.lr, "model": cfg["model"],
        "targets": lora and lora["targets"], "r": lora and lora["r"], "alpha": lora and lora["alpha"],
        "lora_dropout": lora and lora.get("dropout"), "rslora": lora and bool(lora.get("rslora", False)),
        "train_size": args.train_size, "epochs": epochs, "min_steps": args.min_steps,
        "max_steps": args.max_steps, "batch_size": args.batch_size or t["batch_size"],
        "max_len": t["max_len"], "debug_tiny": args.debug_tiny, "save_ckpt": args.save_ckpt,
        "save_adapter": args.save_adapter, "split_seed": cfg["split_seed"], "optim": cfg["optim"],
        "eval_every_steps": t.get("eval_every_steps"), "eval_every_epochs": t.get("eval_every_epochs"),
        "lora": lora,
    }


# --------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, loader, dev: torch.device, use_amp: bool) -> dict:
    model.eval()
    logits_all, labels_all = [], []
    for b in loader:
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
        logits_all.append(out.logits.float().cpu())
        labels_all.append(b["labels"].cpu())
    model.train()
    logits = torch.cat(logits_all).numpy()
    labels = torch.cat(labels_all).numpy()
    return {**metrics(logits, labels), "logits": logits, "labels": labels}


def metrics(logits: np.ndarray, labels: np.ndarray) -> dict:
    pred = logits.argmax(-1)
    acc = float((pred == labels).mean())
    f1s = []
    for c in np.unique(labels):
        tp = np.sum((pred == c) & (labels == c))
        fp = np.sum((pred == c) & (labels != c))
        fn = np.sum((pred != c) & (labels == c))
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    tp1 = np.sum((pred == 1) & (labels == 1))
    f1_pos = 2 * tp1 / max(2 * tp1 + np.sum((pred == 1) & (labels != 1)) + np.sum((pred != 1) & (labels == 1)), 1)
    return {"acc": acc, "f1_macro": float(np.mean(f1s)), "f1_pos": float(f1_pos)}


# --------------------------------------------------------------------------- train
def param_groups(model, weight_decay: float):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if (n.endswith(".bias") or "LayerNorm" in n) else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def train_run(rc: dict) -> dict:
    dev = device()
    use_amp = bool(rc["optim"]["fp16"]) and dev.type == "cuda"
    cfg_task = load_config()["tasks"][rc["task"]]

    seed_everything(rc["seed"])
    d = data_mod.load_task(rc["task"], cfg_task, rc["model"], rc["split_seed"],
                           train_size=rc["train_size"], debug_tiny=rc["debug_tiny"])
    seed_everything(rc["seed"])            # model init must not depend on how much RNG data loading used
    model, params = methods.build(rc["base_method"], rc["model"], cfg_task["num_labels"],
                                  lora=rc["lora"], debug_tiny=rc["debug_tiny"])
    model.to(dev)

    train_loader = data_mod.make_loader(d["train"], rc["batch_size"], shuffle=True, seed=rc["seed"])
    dev_loader = data_mod.make_loader(d["dev"], 64, shuffle=False, seed=0)
    test_loader = data_mod.make_loader(d["test"], 64, shuffle=False, seed=0)

    steps_per_epoch = len(train_loader)
    total_steps = int(round(rc["epochs"] * steps_per_epoch))
    if rc["min_steps"]:
        total_steps = max(total_steps, rc["min_steps"])
    if rc["max_steps"]:
        total_steps = min(total_steps, rc["max_steps"])
    if rc["eval_every_steps"]:
        eval_every = rc["eval_every_steps"]
    else:
        eval_every = max(1, int(round(rc["eval_every_epochs"] * steps_per_epoch)))
    eval_every = min(eval_every, total_steps)

    o = rc["optim"]
    opt = torch.optim.AdamW(param_groups(model, o["weight_decay"]), lr=rc["lr"],
                            betas=tuple(o["adam_betas"]), eps=o["adam_eps"])
    sched = get_linear_schedule_with_warmup(opt, int(o["warmup_ratio"] * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    curve, best = [], {"dev_acc": -1.0}
    step, train_time, tokens, n_nonfinite = 0, 0.0, 0, 0
    model.train()
    cuda_sync()
    t0 = time.perf_counter()
    it = iter(train_loader)
    while step < total_steps:
        try:
            b = next(it)
        except StopIteration:
            it = iter(train_loader)
            b = next(it)
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        tokens += int(b["attention_mask"].sum())
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            out = model(**b)
        loss = out.loss
        if not torch.isfinite(loss):
            n_nonfinite += 1
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), o["max_grad_norm"])
        scaler.step(opt)
        scaler.update()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % eval_every == 0 or step == total_steps:
            cuda_sync()
            train_time += time.perf_counter() - t0          # evaluation time is excluded (7.9)
            ev = evaluate(model, dev_loader, dev, use_amp)
            curve.append({"step": step, "epoch": step / steps_per_epoch, "train_time_s": train_time,
                          "tokens": tokens, "dev_acc": ev["acc"], "dev_f1_pos": ev["f1_pos"],
                          "loss": float(loss.detach())})
            if ev["acc"] > best["dev_acc"]:
                best = {"dev_acc": ev["acc"], "dev_f1_pos": ev["f1_pos"], "step": step,
                        "train_time_s": train_time, "state": methods.trainable_state(model)}
            cuda_sync()
            t0 = time.perf_counter()

    peak_alloc = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None
    peak_reserved = torch.cuda.max_memory_reserved() / 2**30 if dev.type == "cuda" else None

    # Test is read once, at the best-dev checkpoint.
    methods.load_trainable_state(model, best.pop("state"))
    te = evaluate(model, test_loader, dev, use_amp)
    name = run_name(rc)
    PREDS_DIR.mkdir(exist_ok=True)
    np.savez_compressed(PREDS_DIR / f"{name}.npz", logits=te["logits"], labels=te["labels"])

    ckpt = None
    if rc["save_ckpt"] and methods.method_family(rc["base_method"]) == "ft":
        CKPT_DIR.mkdir(exist_ok=True)
        ckpt = CKPT_DIR / f"{name}.fp16.pt"
        torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, ckpt)
    if rc["save_adapter"] and methods.method_family(rc["base_method"]) == "lora":
        CKPT_DIR.mkdir(exist_ok=True)
        ckpt = CKPT_DIR / name
        model.save_pretrained(ckpt)

    return {
        "params": params,
        "data": d["meta"],
        "steps_total": total_steps, "steps_per_epoch": steps_per_epoch, "eval_every": eval_every,
        "train_time_s": train_time, "tokens": tokens, "nonfinite_losses": n_nonfinite,
        "peak_mem_alloc_gb": peak_alloc, "peak_mem_reserved_gb": peak_reserved,
        "best": best, "curve": curve,
        "test": {k: te[k] for k in ("acc", "f1_macro", "f1_pos")},
        "preds_file": f"preds/{name}.npz", "ckpt": str(ckpt.relative_to(ROOT)) if ckpt else None,
    }


# --------------------------------------------------------------------------- cli
def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--family", required=True)
    p.add_argument("--task", required=True, choices=["sst2", "mrpc", "rte"])
    p.add_argument("--method", required=True, help="label, e.g. lora_qv or lora_q_r16")
    p.add_argument("--base_method", default=None, help="config method if --method is a variant label")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--targets", default=None)
    p.add_argument("--r", type=int, default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--rslora", action="store_true", default=None)
    p.add_argument("--train_size", type=int, default=None)
    p.add_argument("--epochs", type=float, default=None)
    p.add_argument("--min_steps", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--save_adapter", action="store_true")
    p.add_argument("--debug_tiny", action="store_true", help="offline tiny model + synthetic data")
    p.add_argument("--force", action="store_true", help="re-run even if a finished record exists")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse(argv)
    rc = resolve_run_config(args, load_config())
    path = result_path(rc)
    if is_done(rc) and not args.force:
        print(f"skip (done): {path.name}")
        return {"status": "skipped"}
    record = {"run_id": run_id(rc), "name": run_name(rc), "config": rc, "env": environment(),
              "status": "running"}
    write_json_atomic(path, record)
    t_start = time.time()
    try:
        record.update(train_run(rc))
        record["status"] = "done"
    except torch.cuda.OutOfMemoryError:
        record["status"] = "oom"
        record["error"] = traceback.format_exc()
    except Exception:
        record["status"] = "failed"
        record["error"] = traceback.format_exc()
    record["wall_time_s"] = time.time() - t_start
    write_json_atomic(path, record)
    msg = record.get("test", {}).get("acc")
    print(f"{record['status']}: {path.name}  test_acc={msg}  wall={record['wall_time_s']:.0f}s")
    if record["status"] == "failed":
        print(record["error"])
    return record


if __name__ == "__main__":
    main()
