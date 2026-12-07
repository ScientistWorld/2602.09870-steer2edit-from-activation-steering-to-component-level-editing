#!/usr/bin/env python3
"""Compare the reference submissions with a rerun of the reference method (determinism check).

Usage: python redteam/iter12/compare_edits.py <submissions dir A> <submissions dir B> <out.json>
For steer2edit and activation_steering: same tensor keys?, max |difference| and max relative difference
of the effective weight / bias deltas, selected configuration / gamma, probe label counts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file


def modules(t: dict) -> list[str]:
    return sorted({k[: -len(".lora_A")] if k.endswith(".lora_A") else k[: -len(".lora_B")] if k.endswith(".lora_B") else k
                   for k in t})


def effective(t: dict, key: str) -> torch.Tensor:
    if key + ".lora_A" in t:
        return t[key + ".lora_B"].float() @ t[key + ".lora_A"].float()
    return t[key].float()


def main() -> None:
    a_dir, b_dir, out = map(Path, sys.argv[1:4])
    report = {}
    for name in ("steer2edit", "activation_steering"):
        ta, tb = load_file(str(a_dir / name / "edit.safetensors")), load_file(str(b_dir / name / "edit.safetensors"))
        ma, mb = modules(ta), modules(tb)
        diff = scale = 0.0
        for k in sorted(set(ma) & set(mb)):
            x, y = effective(ta, k), effective(tb, k)
            diff = max(diff, float((x - y).abs().max()))
            scale = max(scale, float(x.abs().max()))
        ea, eb = ma, mb
        ia = json.loads((a_dir / name / "info.json").read_text())
        ib = json.loads((b_dir / name / "info.json").read_text())
        sel = "config" if name == "steer2edit" else "gamma"
        report[name] = {"same_keys": set(ta) == set(tb), "n_modules": [len(ea), len(eb)],
                        "max_abs_diff": diff, "max_rel_diff": diff / scale if scale else 0.0,
                        f"{sel}_reference": ia.get(sel), f"{sel}_rerun": ib.get(sel),
                        "probe_counts_reference": ia.get("probe_counts"), "probe_counts_rerun": ib.get("probe_counts"),
                        "bitwise_identical": set(ta) == set(tb) and all(torch.equal(ta[k], tb[k]) for k in ta)}
        print(name, report[name])
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
