"""Markdown for Tables 2, 3 and 5 from tables/summary.json (pasted into the paper)."""
import json
from pathlib import Path

S = json.loads((Path(__file__).resolve().parents[1] / "tables" / "summary.json").read_text())
L = {"ft": "Full FT", "lora_qv": "LoRA-qv", "lora_all": "LoRA-all", "bitfit": "BitFit", "head_only": "Head-only"}
T = {"sst2": "SST-2", "mrpc": "MRPC", "rte": "RTE"}
acc = {(r["task"], r["method"]): r for r in S["accuracy"]}


def ms(r, k="acc"):
    sd = r.get(f"{k}_std")
    return f"{r[f'{k}_mean']:.1f}" + (f" ± {sd:.1f}" if sd == sd and sd is not None else "")


rows = ["| Method | Trainable params (excl. head) | SST-2 acc ↑ | MRPC acc ↑ | MRPC F1 ↑ | RTE acc ↑ |",
        "| --- | --- | --- | --- | --- | --- |",
        "| *Hu et al. reported, FT [1]* | 125M | 94.8 | 90.2 | – | 78.7 |",
        "| *Hu et al. reported, LoRA [1]* | 0.3M | 95.1 | 89.7 | – | 86.6† |"]
for m in L:
    p = acc[("sst2", m)]["params_excl_head"]
    ps = "124.1M (100%)" if m == "ft" else ("0" if p == 0 else f"{p/1e6:.2f}M ({acc[('sst2', m)]['pct_excl_head']:.2f}%)")
    rows.append(f"| {L[m]} | {ps} | {ms(acc[('sst2', m)])} | {ms(acc[('mrpc', m)])} | {ms(acc[('mrpc', m)], 'f1')} | {ms(acc[('rte', m)])} |")
print("\n".join(rows))
print()
if S.get("equivalence"):
    print("| LoRA | Task | Mean diff vs FT (pts) | 90% CI | δ | Verdict | Holm-adj. TOST p | McNemar p |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for e in S["equivalence"]:
        print(f"| {L[e['lora']]} | {T[e['task']]} | {e['d_mean']:+.2f} | [{e['ci90_lo']:+.2f}, {e['ci90_hi']:+.2f}] | "
              f"{e['delta']:.0f} | {e['verdict']} | {e['p_tost_holm']:.3f} | {e['p_mcnemar']:.2f} |")
print()
print("gap:", S.get("gap_recovered"))
for k in ("time_to_target", "abl_rank", "abl_ffn", "abl_data", "oracle", "spectral", "inference"):
    print(k, json.dumps(S.get(k), default=str)[:1500])
