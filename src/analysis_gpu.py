"""Analyses that need the saved checkpoints (run on Kaggle after the training runs).

1. Rank-truncation oracle (Stage 7.8, oracle-all): for each saved FT checkpoint, replace every encoder
   linear update dW = W_FT - W0 by its best rank-r approximation and evaluate on the test set.
2. Spectral metrics of the FT update for Wq and Wv (stable rank, rank for 90% energy, energy in top 8).
3. Intruder dimensions (Shuttleworth et al., Alg. 1) for FT and LoRA-qv (merged): among the top-k left
   singular vectors of the tuned matrix, count those whose max |cosine| to every pretrained left singular
   vector is below epsilon.

Writes results/analysis_oracle.json and results/analysis_spectral.json.

Example:
  python src/analysis_gpu.py
  python src/analysis_gpu.py --debug_tiny     # offline smoke test
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

import data as data_mod
import methods
from common import CKPT_DIR, RESULTS_DIR, device, load_config, seed_everything, write_json_atomic
from train import evaluate

LIN = re.compile(r".*encoder\.layer\.(\d+)\.(attention\.self\.(query|key|value)|attention\.output\.dense|"
                 r"intermediate\.dense|output\.dense)\.weight$")
RANKS = [1, 2, 4, 8, 16, 32, 64, 128, 768]
EPS = [0.3, 0.5, 0.7]
TOPK = 10


def record_for(name: str) -> dict:
    return json.loads((RESULTS_DIR / f"{name}.json").read_text())


def base_model(rc: dict, num_labels: int):
    seed_everything(rc["seed"])           # debug: reproduces the random init; real: pretrained encoder
    return methods.base_model(rc["model"], num_labels, rc["debug_tiny"])


def encoder_linears(sd: dict) -> list[str]:
    return [k for k in sd if LIN.match(k) and not k.startswith("classifier")]


def short(k: str) -> str:
    m = LIN.match(k)
    kind = {"attention.self.query": "q", "attention.self.key": "k", "attention.self.value": "v",
            "attention.output.dense": "o", "intermediate.dense": "ffn_in", "output.dense": "ffn_out"}[m.group(2)]
    return f"L{m.group(1)}.{kind}"


def spectral(dW: torch.Tensor) -> dict:
    s = torch.linalg.svdvals(dW.float())
    e = (s ** 2)
    cum = torch.cumsum(e, 0) / e.sum()
    return {"stable_rank": float(e.sum() / e[0]), "rank90": int((cum < 0.9).sum()) + 1,
            "energy_top8": float(cum[min(7, len(cum) - 1)]), "fro": float(e.sum().sqrt())}


def intruders(W0: torch.Tensor, W: torch.Tensor) -> dict:
    U0 = torch.linalg.svd(W0.float(), full_matrices=False)[0]
    U = torch.linalg.svd(W.float(), full_matrices=False)[0][:, :TOPK]
    maxcos = (U.T @ U0).abs().max(dim=1).values
    return {f"eps{e}": int((maxcos < e).sum()) for e in EPS}


@torch.no_grad()
def run(debug_tiny: bool):
    cfg = load_config()
    dev = device()
    out_oracle, out_spec = [], []
    ft_ckpts = sorted(CKPT_DIR.glob("main_fast_*_ft_*.fp16.pt")) or sorted(CKPT_DIR.glob("*_ft_*.fp16.pt"))
    for ck in ft_ckpts:
        name = ck.name.replace(".fp16.pt", "")
        rec = record_for(name)
        rc = rec["config"]
        if rc["debug_tiny"] != debug_tiny:
            continue
        task = rc["task"]
        tcfg = cfg["tasks"][task]
        print(f"== {name}", flush=True)
        ft_sd = {k: v.float() for k, v in torch.load(ck, map_location="cpu").items()}
        base = base_model(rc, tcfg["num_labels"])
        w0 = {k: v.detach().float().clone() for k, v in base.state_dict().items()}
        keys = encoder_linears(ft_sd)

        svd = {}
        for k in keys:
            dW = (ft_sd[k] - w0[k]).to(dev)
            U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
            svd[k] = (U.cpu(), S.cpu(), Vh.cpu())
            if short(k).endswith((".q", ".v")):
                out_spec.append({"run": name, "task": task, "seed": rc["seed"], "method": "ft",
                                 "matrix": short(k), **spectral(dW.cpu()),
                                 "intruders": intruders(w0[k], ft_sd[k])})

        d = data_mod.load_task(task, tcfg, rc["model"], rc["split_seed"], debug_tiny=debug_tiny)
        test_loader = data_mod.make_loader(d["test"], 64, shuffle=False, seed=0)
        model = base_model(rc, tcfg["num_labels"]).to(dev)
        accs = {}
        for r in RANKS + ["full"]:
            sd = dict(ft_sd)
            if r != "full":
                for k in keys:
                    U, S, Vh = svd[k]
                    rr = min(r, S.numel())
                    sd[k] = w0[k] + (U[:, :rr] * S[:rr]) @ Vh[:rr]
            model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in sd.items()}, strict=False)
            ev = evaluate(model, test_loader, dev, use_amp=dev.type == "cuda")
            accs[str(r)] = ev["acc"]
            print(f"   rank {r}: test acc {ev['acc']:.4f}", flush=True)
        out_oracle.append({"run": name, "task": task, "seed": rc["seed"], "test_acc_by_rank": accs,
                           "ft_test_acc": rec["test"]["acc"]})

    # LoRA adapters (merged) for intruder dimensions and the update spectrum
    from peft import PeftModel
    for ad in sorted(CKPT_DIR.glob("*lora_qv*")):
        if not ad.is_dir():
            continue
        name = ad.name
        rec = record_for(name)
        rc = rec["config"]
        if rc["debug_tiny"] != debug_tiny:
            continue
        tcfg = cfg["tasks"][rc["task"]]
        methods._disable_peft_torchao()
        base = base_model(rc, tcfg["num_labels"])
        w0 = {k: v.detach().float().clone() for k, v in base.state_dict().items()}
        merged = PeftModel.from_pretrained(base, str(ad)).merge_and_unload()
        sd = {k: v.float() for k, v in merged.state_dict().items()}
        for k in encoder_linears(sd):
            if short(k).endswith((".q", ".v")):
                out_spec.append({"run": name, "task": rc["task"], "seed": rc["seed"], "method": rc["method"],
                                 "r": rc["r"], "matrix": short(k), **spectral(sd[k] - w0[k]),
                                 "intruders": intruders(w0[k], sd[k])})
        print(f"== {name}: spectral done", flush=True)

    write_json_atomic(RESULTS_DIR / "analysis_oracle.json", {"ranks": RANKS, "runs": out_oracle})
    write_json_atomic(RESULTS_DIR / "analysis_spectral.json", {"eps": EPS, "topk": TOPK, "rows": out_spec})
    print("analysis written", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug_tiny", action="store_true")
    run(ap.parse_args().debug_tiny)
