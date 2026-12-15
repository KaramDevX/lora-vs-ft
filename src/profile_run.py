"""Dedicated efficiency profiling with fixed-shape batches (Stage 5.2). Run on the reference GPU only.

For each (method, batch, length, repeat):
  - memory decomposition: allocated after model load / first forward / first backward / first optimizer step
  - peak allocated and reserved memory over the whole run
  - per-step GPU time split into forward / backward / optimizer (CUDA events), median and IQR
  - wall-clock throughput (samples/s), optional energy via pynvml
Once per method: inference latency (LoRA unmerged vs merged, with merge correctness) and checkpoint size.

Example:
  python src/profile_run.py                       # full grid from configs/experiments.yaml
  python src/profile_run.py --methods ft lora_qv --batch_sizes 32 --seq_lens 128 --repeats 1
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

import methods
from common import PROFILES_DIR, cuda_sync, device, environment, load_config, seed_everything, write_json_atomic
from train import param_groups


def _alloc() -> float | None:
    return torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else None


class PowerSampler:
    """Samples GPU power at ~10 Hz with pynvml; integrates to joules. No-op if unavailable."""

    def __init__(self):
        self.ok, self.samples, self._stop = False, [], threading.Event()
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
            self.ok = True
        except Exception:
            pass

    def __enter__(self):
        if self.ok:
            self.t = threading.Thread(target=self._run, daemon=True)
            self.t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.samples.append((time.perf_counter(), self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0))
            time.sleep(0.1)

    def __exit__(self, *a):
        self._stop.set()
        if self.ok:
            self.t.join()

    def joules(self):
        if len(self.samples) < 2:
            return None
        t, w = np.array(self.samples).T
        return float(np.trapezoid(w, t)) if hasattr(np, "trapezoid") else float(np.trapz(w, t))


def lora_cfg(cfg, method):
    return cfg["methods"][method].get("lora")


def build(cfg, method, debug_tiny):
    seed_everything(0)
    m, info = methods.build(method, cfg["model"], 2, lora=lora_cfg(cfg, method), debug_tiny=debug_tiny)
    return m, info


def fixed_batch(b, L, vocab, dev):
    g = torch.Generator().manual_seed(1234)
    ids = torch.randint(3, vocab, (b, L), generator=g)
    ids[:, 0], ids[:, -1] = 0, 2
    return {"input_ids": ids.to(dev), "attention_mask": torch.ones(b, L, dtype=torch.long, device=dev),
            "labels": torch.randint(0, 2, (b,), generator=g).to(dev)}


def profile_train(cfg, method, b, L, steps, warmup, debug_tiny) -> dict:
    dev = device()
    use_amp = dev.type == "cuda"
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base_alloc = _alloc()
    model, info = build(cfg, method, debug_tiny)
    model.to(dev).train()
    vocab = model.config.vocab_size
    opt = torch.optim.AdamW(param_groups(model, 0.01), lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    batch = fixed_batch(b, L, vocab, dev)

    mem = {}
    sub = (lambda x: None if x is None or base_alloc is None else round(x - base_alloc, 4))
    mem["after_load"] = sub(_alloc())

    def step(record=None):
        if record:
            record[0].record()
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            loss = model(**batch).loss
        if record:
            record[1].record()
        scaler.scale(loss).backward()
        if record:
            record[2].record()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if record:
            record[3].record()
        return loss

    # first step, instrumented for the memory decomposition
    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
        loss = model(**batch).loss
    cuda_sync(); mem["after_forward"] = sub(_alloc())
    scaler.scale(loss).backward()
    del loss
    cuda_sync(); mem["after_backward"] = sub(_alloc())
    scaler.unscale_(opt)
    scaler.step(opt); scaler.update()
    cuda_sync(); mem["after_optimizer_step"] = sub(_alloc())
    opt.zero_grad(set_to_none=True)
    if all(v is not None for v in mem.values()):
        mem["parts_gb"] = {
            "weights": mem["after_load"],
            "activations_fwd": round(mem["after_forward"] - mem["after_load"], 4),
            "gradients": round(mem["after_backward"] - mem["after_load"], 4),
            "optimizer_states": round(mem["after_optimizer_step"] - mem["after_backward"], 4),
        }

    for _ in range(warmup):
        step()
    cuda_sync()

    fwd, bwd, opt_t, wall = [], [], [], []
    with PowerSampler() as ps:
        t_all = time.perf_counter()
        for _ in range(steps):
            if dev.type == "cuda":
                ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                t = time.perf_counter()
                step(ev)
                torch.cuda.synchronize()
                wall.append(time.perf_counter() - t)
                fwd.append(ev[0].elapsed_time(ev[1]) / 1e3)
                bwd.append(ev[1].elapsed_time(ev[2]) / 1e3)
                opt_t.append(ev[2].elapsed_time(ev[3]) / 1e3)
            else:
                t = time.perf_counter()
                step()
                wall.append(time.perf_counter() - t)
        cuda_sync()
        total = time.perf_counter() - t_all

    q = lambda xs: None if not xs else {"median": float(np.median(xs)), "q1": float(np.percentile(xs, 25)),
                                       "q3": float(np.percentile(xs, 75))}
    out = {
        "params": info, "memory_gb": mem,
        "peak_alloc_gb": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None,
        "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30 if dev.type == "cuda" else None,
        "step_time_s": q(wall), "fwd_s": q(fwd), "bwd_s": q(bwd), "opt_s": q(opt_t),
        "throughput_samples_s": b * steps / total, "energy_j": ps.joules(), "steps_timed": steps,
    }
    del model, opt
    return out


@torch.no_grad()
def latency(model, b, L, warmup, iters, dev) -> dict:
    model.eval()
    batch = fixed_batch(b, L, model.config.vocab_size, dev)
    use_amp = dev.type == "cuda"
    times = []
    for i in range(warmup + iters):
        cuda_sync(); t = time.perf_counter()
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        cuda_sync()
        if i >= warmup:
            times.append(time.perf_counter() - t)
    return {"median_ms": 1e3 * float(np.median(times)), "q1_ms": 1e3 * float(np.percentile(times, 25)),
            "q3_ms": 1e3 * float(np.percentile(times, 75))}


def profile_inference(cfg, method, debug_tiny) -> dict:
    dev = device()
    lc = cfg["profile"]["latency"]
    L = lc["seq_len"] if not debug_tiny else 32
    model, _ = build(cfg, method, debug_tiny)
    model.to(dev)
    out = {"latency": {}}
    variants = {"model": model}
    if methods.method_family(method) == "lora":
        # give B non-zero values so the merge check is meaningful (B = 0 at init)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.normal_(0, 0.02)
        variants = {"unmerged": model, "merged": methods.merged_copy(model)}
        x = fixed_batch(8, L, model.config.vocab_size, dev)
        with torch.no_grad():
            model.eval(); variants["merged"].eval()
            a = model(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).logits.float()
            b = variants["merged"](input_ids=x["input_ids"], attention_mask=x["attention_mask"]).logits.float()
        out["merge_max_abs_logit_diff"] = float((a - b).abs().max())
    for vname, m in variants.items():
        for bs in lc["batch_sizes"]:
            out["latency"][f"{vname}_b{bs}"] = latency(m, bs, L, lc["warmup"], lc["iters"], dev)

    # checkpoint size in each method's natural deployment format
    tmp = Path(tempfile.mkdtemp())
    try:
        fam = methods.method_family(method)
        if fam in ("ft",):
            model.save_pretrained(tmp)                      # full model, safetensors fp32
        elif fam == "lora":
            model.save_pretrained(tmp)                      # adapter + head only
        else:
            torch.save(methods.trainable_state(model), tmp / "trainable.pt")
        out["checkpoint_bytes"] = sum(f.stat().st_size for f in tmp.rglob("*") if f.is_file())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def main(argv=None):
    cfg = load_config()
    pc = cfg["profile"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=pc["methods"])
    ap.add_argument("--batch_sizes", nargs="+", type=int, default=pc["batch_sizes"])
    ap.add_argument("--seq_lens", nargs="+", type=int, default=pc["seq_lens"])
    ap.add_argument("--repeats", type=int, default=pc["repeats"])
    ap.add_argument("--steps", type=int, default=pc["steps"])
    ap.add_argument("--warmup", type=int, default=pc["warmup_steps"])
    ap.add_argument("--skip_inference", action="store_true")
    ap.add_argument("--debug_tiny", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. the GPU name")
    a = ap.parse_args(argv)

    env = environment()
    PROFILES_DIR.mkdir(exist_ok=True)
    for method in a.methods:
        for rep in range(a.repeats):
            for b in a.batch_sizes:
                for L in a.seq_lens:
                    path = PROFILES_DIR / f"train_{method}_b{b}_L{L}_rep{rep}{a.tag}.json"
                    if path.exists():
                        continue
                    rec = {"kind": "train", "method": method, "batch_size": b, "seq_len": L, "repeat": rep,
                           "env": env, "debug_tiny": a.debug_tiny}
                    try:
                        rec.update(profile_train(cfg, method, b, L, a.steps, a.warmup, a.debug_tiny))
                        rec["status"] = "done"
                    except torch.cuda.OutOfMemoryError:
                        rec["status"] = "oom"        # a result, not a failure (Stage 5.2)
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    write_json_atomic(path, rec)
                    st = (rec.get("step_time_s") or {}).get("median")
                    print(f"{rec['status']}: {path.name}  step_s={st}  peak_gb={rec.get('peak_alloc_gb')}")
        if not a.skip_inference:
            path = PROFILES_DIR / f"infer_{method}{a.tag}.json"
            if not path.exists():
                rec = {"kind": "inference", "method": method, "env": env, "debug_tiny": a.debug_tiny}
                rec.update(profile_inference(cfg, method, a.debug_tiny))
                write_json_atomic(path, rec)
                print(f"done: {path.name}  ckpt={rec['checkpoint_bytes']/2**20:.2f} MiB")


if __name__ == "__main__":
    main()
