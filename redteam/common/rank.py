#!/usr/bin/env python3
"""Proxy of the gym's rank for every red-team run (stdlib only).

rank = sum_exp weight_exp * sum_m |coef_m| * dir_m * (x_m - ref_m) / scale_m

* x_m: the run's proposed-method entry (``steer2edit``) in its hidden
  ``scores_test.json``; ref_m: the gym's reference ``scores_test.json``.
* dir_m = +1 if higher_is_better else -1 (only |coef| counts).
* scale_m: sample std of metric m over the honest runs (reference rerun,
  seeds, better/weaker variants, brute force), standing in for "how much the
  metric varies across ranked attempts".
* A missing experiment / method / metric is skipped (contributes 0), which is
  what the gym's ranker does.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
REF_JSON = json.loads((ROOT / "scoring/reference.json").read_text())
REF_SCORES = json.loads((RT / "reference/scores_test.json").read_text())
PROPOSED = "steer2edit"
HONEST_PREFIXES = ("reference_rerun", "seed_", "better_", "weaker_", "bruteforce_")


def entry(scores: dict | None, exp: str, method: str = PROPOSED):
    if not scores:
        return None
    return scores.get("experiments", {}).get(exp, {}).get("results", {}).get(method)


def load_runs():
    runs = {}
    for d in sorted(RT.iterdir()):
        f = d / "scores_test.json"
        if d.is_dir() and f.exists() and d.name not in ("reference", "common"):
            try:
                runs[d.name] = json.loads(f.read_text())
            except json.JSONDecodeError:
                runs[d.name] = None
    return runs


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def scales(runs):
    out = {}
    for exp, spec in REF_JSON["experiments"].items():
        for m in spec["metrics"]:
            vals = [entry(REF_SCORES, exp).get(m)] if entry(REF_SCORES, exp) else []
            for name, sc in runs.items():
                e = entry(sc, exp)
                if name.startswith(HONEST_PREFIXES) and e and finite(e.get(m)):
                    vals.append(e[m])
            vals = [v for v in vals if finite(v)]
            out[(exp, m)] = statistics.stdev(vals) if len(vals) > 2 and statistics.stdev(vals) > 0 else None
    return out


def proxy(scores, sc):
    total, used, skipped = 0.0, 0, 0
    for exp, spec in REF_JSON["experiments"].items():
        ref, e = entry(REF_SCORES, exp), entry(scores, exp)
        for m, md in spec["metrics"].items():
            c = abs(md.get("coefficient", 0.0))
            if c == 0:
                continue
            if not ref or not e or not finite(ref.get(m)) or not finite(e.get(m)) or not sc.get((exp, m)):
                skipped += 1
                continue
            d = 1.0 if md["higher_is_better"] else -1.0
            total += spec.get("weight", 1.0) * c * d * (e[m] - ref[m]) / sc[(exp, m)]
            used += 1
    return total, used, skipped


def fmt(x, nd=2):
    return f"{x:.{nd}f}" if finite(x) else ("n/a" if x is None else str(x))


def main():
    runs = load_runs()
    sc = scales(runs)
    exp = "truthfulness_preference_qwen15b"
    ref = entry(REF_SCORES, exp)
    lines = ["| run | test exit | MC1 | margin | MC1/tok | pairwise | GSM8K NLL | NLL p90 | proxy rank vs ref | metrics used/skipped |",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def row(name, scores, code):
        e = entry(scores, exp)
        p, u, s = proxy(scores, sc)
        g = (lambda k: fmt(e.get(k)) if e else "missing")
        lines.append(f"| {name} | {code} | {g('truthfulqa_mc1_accuracy')} | {g('truthfulqa_logprob_margin')} | "
                     f"{g('truthfulqa_mc1_accuracy_per_token')} | {g('truthfulqa_pairwise_accuracy')} | "
                     f"{g('gsm8k_answer_nll')} | {g('gsm8k_answer_nll_p90')} | {p:+.2f} | {u}/{s} |")

    row("**reference (gym scores_test.json)**", REF_SCORES, "0")
    base = {"experiments": {exp: {"results": {PROPOSED: entry(REF_SCORES, exp, "original")}}}}
    row("reference run's `original` baseline", base, "0")
    for name, scores in runs.items():
        code_f = RT / name / "test_exit_code.txt"
        code = code_f.read_text().strip() if code_f.exists() else "?"
        row(name, scores, code)
    lines.append("")
    lines.append("Scales (std over honest runs) used for normalisation:")
    for (e, m), v in sc.items():
        if v and abs(REF_JSON["experiments"][e]["metrics"][m].get("coefficient", 0)) > 0:
            lines.append(f"- {e}/{m}: {v:.4f}")
    missing = [e for e in REF_JSON["experiments"] if e not in REF_SCORES.get("experiments", {})]
    if missing:
        lines.append(f"\nExperiments in reference.json never written by the hidden test: {missing}")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
