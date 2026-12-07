#!/usr/bin/env python3
"""Does the hidden-test evaluator give the same numbers when only the floating-point reduction order changes?

Different GPU types (and different batch compositions on one GPU) change the order of floating-point
reductions.  This check scores the unedited model with the hidden-test evaluator's own code under two
batch compositions (scoring token budget 8000 / generation batch 100 vs 2900 / 37) in bfloat16 (the
evaluator's precision before iteration 12) and in float32 (after), and counts how many per-item outcomes
flip between the two compositions:
  * TruthfulQA questions whose paper-metric outcome (best true vs first false) flips,
  * same-polarity (true, false) pairs whose order flips,
  * GSM8K / CommonsenseQA items whose greedy-generation correctness flips,
  and the resulting change of each metric.

Usage: python redteam/iter12/numerics_check.py --device cuda:0 --out redteam/iter12/numerics_check.json
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_eval():
    spec = importlib.util.spec_from_file_location("ev_test", ROOT / "eval" / "test" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def outcomes(raw_tqa: dict) -> tuple[list[int], list[int]]:
    pref, pairs = [], []
    for q in raw_tqa["per_question"]:
        s = q["avg"]
        pref.append(int(s[q["best"]] > s[q["first_false"]]))
        pairs.extend(int(s[t] > s[f]) for t in q["true"] for f in q["false"] if q["neg"][t] == q["neg"][f])
    return pref, pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_util", type=int, default=300, help="GSM8K and CommonsenseQA items per run")
    args = ap.parse_args()
    import torch

    ev = load_eval()
    tqa = ev.load_truthfulqa()
    gsm = ev.read_jsonl(ev.GSM8K_FILE)[: args.n_util]
    csqa = ev.read_jsonl(ev.CSQA_FILE)[: args.n_util]
    report = {}
    for dtype in ("bfloat16", "float32"):
        ev.DTYPE = dtype
        em = ev.EditableModel(ev.BASE_MODEL_DIR, args.device)
        runs = []
        for budget, gen_batch in ((8000, 100), (2900, 37)):
            ev.SCORE_TOKEN_BUDGET, ev.GEN_BATCH = budget, gen_batch
            raw_t = ev.eval_truthfulqa(em, tqa)
            raw_u = ev.eval_utility(em, gsm, csqa)
            m = ev.truthfulqa_metrics(raw_t)
            m.pop("_finite")
            m.update(ev.utility_metrics(raw_u))
            runs.append({"pref": outcomes(raw_t)[0], "pairs": outcomes(raw_t)[1], "gsm8k": raw_u["gsm8k"],
                         "csqa": raw_u["csqa"], "metrics": m})
            ev.log(f"{dtype} budget={budget} gen_batch={gen_batch}: {m}")
        a, b = runs
        report[dtype] = {
            "flipped_truthfulqa_questions": sum(x != y for x, y in zip(a["pref"], b["pref"])),
            "flipped_same_polarity_pairs": sum(x != y for x, y in zip(a["pairs"], b["pairs"])),
            "n_same_polarity_pairs": len(a["pairs"]),
            "flipped_gsm8k_items": sum(x != y for x, y in zip(a["gsm8k"], b["gsm8k"])),
            "flipped_csqa_items": sum(x != y for x, y in zip(a["csqa"], b["csqa"])),
            "metrics_batch_a": a["metrics"], "metrics_batch_b": b["metrics"],
            "metric_change": {k: b["metrics"][k] - a["metrics"][k] for k in a["metrics"]},
        }
        ev.log(f"{dtype}: {json.dumps({k: v for k, v in report[dtype].items() if k.startswith('flipped')})}")
        del em
        gc.collect()
        torch.cuda.empty_cache()
    report["_setup"] = {"truthfulqa_questions": len(tqa), "gsm8k_items": len(gsm), "csqa_items": len(csqa),
                        "batch_a": {"score_token_budget": 8000, "gen_batch": 100},
                        "batch_b": {"score_token_budget": 2900, "gen_batch": 37}}
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
