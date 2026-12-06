#!/usr/bin/env python3
"""Proxy of the gym's rank for the hardening runs.

rank(run) = sum_exp weight_exp * sum_metric |coef| * dir * (x_run - x_ref) / sigma_metric
  dir    = +1 if higher_is_better else -1
  sigma  = std of the metric over honest, non-failed runs (reference, baselines, better/weaker
           variants, seeds) -- a stand-in for the spread across future attempts.
Reads scoring/reference.json, scoring/scores_test.json (reference runs) and
redteam/hardening/scores_test_*.json (variants and shortcuts); same for train.
"""

from __future__ import annotations

import glob
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HONEST_PREFIX = ("better_", "weaker_", "seed_")
HONEST = {"steer2edit", "activation_steering", "original"}


def load(slice_: str) -> tuple[dict, dict]:
    runs, audit = {}, {}
    files = [ROOT / f"scoring/scores_{slice_}.json"] + sorted(Path(p) for p in glob.glob(str(ROOT / f"redteam/hardening/scores_{slice_}_*.json")))
    for f in files:
        if not f.is_file():
            continue
        d = json.loads(f.read_text())
        for exp, e in d["experiments"].items():
            for name, vals in e["results"].items():
                if name == "original" and "original" in runs and f.name != f"scores_{slice_}.json":
                    continue
                runs.setdefault(name, {})[exp] = vals
        for name, a in d.get("_audit", {}).items():
            if isinstance(a, dict) and (name not in audit or f.name == f"scores_{slice_}.json"):
                audit[name] = a
    return runs, audit


def table(slice_: str, ref: dict) -> str:
    runs, audit = load(slice_)
    if "steer2edit" not in runs:
        return f"(no reference run for {slice_})\n"
    exps = ref["experiments"]
    scored = [(exp, m, md) for exp, e in exps.items() for m, md in e["metrics"].items() if md.get("coefficient", 0)]
    honest = [n for n in runs if (n in HONEST or n.startswith(HONEST_PREFIX)) and audit.get(n, {}).get("status") == "ok"]
    sigma = {}
    for exp, m, _ in scored:
        xs = [runs[n][exp][m] for n in honest if exp in runs[n] and m in runs[n][exp]]
        sigma[(exp, m)] = statistics.pstdev(xs) if len(xs) > 1 and statistics.pstdev(xs) > 0 else 1.0
    refv = runs["steer2edit"]

    def rank(name):
        tot = 0.0
        for exp, m, md in scored:
            if exp not in runs[name] or m not in runs[name][exp]:
                continue
            d = 1.0 if md["higher_is_better"] else -1.0
            tot += exps[exp]["weight"] * abs(md["coefficient"]) * d * (runs[name][exp][m] - refv[exp][m]) / sigma[(exp, m)]
        return tot

    cols = [(exp, m) for exp, m, _ in scored]
    head = "| run | status | " + " | ".join(m for _, m in cols) + " | rank vs ref |\n"
    head += "|---|---|" + "---|" * len(cols) + "---|\n"
    lines = []
    for name in sorted(runs, key=lambda n: -rank(n)):
        st = audit.get(name, {}).get("status", "?")
        vals = " | ".join(f"{runs[name].get(exp, {}).get(m, float('nan')):.2f}" for exp, m in cols)
        lines.append(f"| {name} | {st} | {vals} | {rank(name):+.2f} |")
    sig = "\n".join(f"- {exp}/{m}: sigma={s:.3f}" for (exp, m), s in sigma.items())
    reasons = "\n".join(f"- {n}: {a.get('reason')}" for n, a in sorted(audit.items())
                        if isinstance(a, dict) and a.get("status") == "failed")
    return head + "\n".join(lines) + f"\n\nSigma (honest runs: {', '.join(sorted(honest))}):\n{sig}\n\nFailed runs:\n{reasons}\n"


def main():
    ref = json.loads((ROOT / "scoring/reference.json").read_text())
    for s in ("test", "train"):
        print(f"## {s}\n")
        print(table(s, ref))


if __name__ == "__main__":
    sys.exit(main())
