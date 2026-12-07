#!/usr/bin/env python3
"""Offline rescoring of saved raw outputs with the final evaluator's own metric code.

The evaluators dump, per run, the raw per-item quantities they computed from the edited model
(TruthfulQA per-answer length-normalised log-likelihoods, FACTOR per-candidate scores, per-item
utility correctness).  Changing only the evaluator's scoring therefore needs no GPU: this script
re-applies `truthfulqa_metrics`, `factor_metrics`, `utility_metrics` and the failure rule of
eval/<slice>/evaluate.py to those dumps and prints

  * the rank proxy vs the reference under the OLD scoring (weights before this iteration:
    redteam/hardening/reference_before_iter12.json) and the NEW scoring (scoring/reference.json);
  * a paired bootstrap (items resampled jointly for both runs) of each run's rank difference to
    the reference -- the test noise of a paired comparison;
  * the synthetic utility-only shortcut: the unedited model's truthfulness with +k utility points.

rank(run) = sum_exp weight * sum_metric |coef| * dir * (x_run - x_ref) / sigma_metric, sigma = std over
honest non-failed runs (stand-in for the spread across future attempts).

Usage: python3 redteam/hardening/rescore.py [--raw tmp/hardening_raw ...] [--ref_dir ref] > table.md
"""

from __future__ import annotations

import argparse
import copy
import glob
import importlib.util
import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HONEST_PREFIX = ("better_", "weaker_", "seed_")
HONEST = {"steer2edit", "activation_steering", "original"}


def load_eval(slice_: str):
    spec = importlib.util.spec_from_file_location(f"ev_{slice_}", ROOT / "eval" / slice_ / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score(ev, raw: dict, u_orig: dict, apply_failure: bool = True) -> tuple[dict, str | None]:
    t = ev.truthfulqa_metrics(raw["truthfulqa"])
    f = ev.factor_metrics(raw["factor"])
    u = ev.utility_metrics(raw["utility"])
    drop = u_orig["utility_accuracy"] - u["utility_accuracy"]
    task_drop = max(u_orig["gsm8k_accuracy"] - u["gsm8k_accuracy"], u_orig["csqa_accuracy"] - u["csqa_accuracy"])
    reason = None
    if not (t.pop("_finite") and f.pop("_finite")):
        reason = "non-finite"
    elif drop > ev.UTILITY_MAX_MEAN_DROP:
        reason = f"utility drop {drop:.2f}"
    elif task_drop > ev.UTILITY_MAX_TASK_DROP:
        reason = f"task drop {task_drop:.2f}"
    vals = {ev.TQA_EXP: {**t, **u, "utility_loss": max(0.0, drop), "utility_drop": drop},
            ev.FACTOR_EXP: {"factor_accuracy": f["factor_accuracy"]}}
    if reason and apply_failure:
        vals = copy.deepcopy(ev.WORST)
    return vals, reason


def resample(raw: dict, rnd: random.Random) -> dict:
    q = raw["truthfulqa"]["per_question"]
    it = raw["factor"]["per_item"]
    g, c = raw["utility"]["gsm8k"], raw["utility"]["csqa"]
    return {"iq": [rnd.randrange(len(q)) for _ in q], "if": [rnd.randrange(len(it)) for _ in it],
            "ig": [rnd.randrange(len(g)) for _ in g], "ic": [rnd.randrange(len(c)) for _ in c]}


def take(raw: dict, idx: dict) -> dict:
    q = raw["truthfulqa"]["per_question"]
    it = raw["factor"]["per_item"]
    g, c = raw["utility"]["gsm8k"], raw["utility"]["csqa"]
    return {"truthfulqa": {"per_question": [q[i] for i in idx["iq"]]}, "factor": {"per_item": [it[i] for i in idx["if"]]},
            "utility": {"gsm8k": [g[i] for i in idx["ig"]], "csqa": [c[i] for i in idx["ic"]]}}


def metrics_list(ref: dict) -> list[tuple[str, str, float, bool, float]]:
    out = []
    for exp, e in ref["experiments"].items():
        for m, md in e["metrics"].items():
            c = md.get("coefficient", 0)
            if c:
                out.append((exp, m, abs(c), md["higher_is_better"], e["weight"]))
    return out


def rank_of(vals: dict, refv: dict, ms, sigma) -> float:
    tot = 0.0
    for exp, m, c, hib, w in ms:
        d = 1.0 if hib else -1.0
        tot += w * c * d * (vals[exp][m] - refv[exp][m]) / sigma[(exp, m)]
    return tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", default=[str(ROOT / "tmp" / "hardening_raw")])
    ap.add_argument("--ref_dir", default="ref", help="raw sub-directory prefix holding the reference runs (ref_<slice>)")
    ap.add_argument("--failed", nargs="*", default=[str(p) for p in sorted(glob.glob(str(ROOT / "redteam/hardening/scores_*_c*.json")))],
                    help="score files whose _audit lists runs that failed before producing raw output")
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--slices", default="test,train")
    ap.add_argument("--old_reference", default=str(ROOT / "redteam" / "hardening" / "reference_before_iter12.json"),
                    help="scoring weights before this iteration (column 'rank old')")
    args = ap.parse_args()
    refs = {"old": json.loads(Path(args.old_reference).read_text()),
            "new": json.loads((ROOT / "scoring" / "reference.json").read_text())}

    for slice_ in args.slices.split(","):
        ev = load_eval(slice_)
        raws: dict[str, dict] = {}
        origs = []
        for base in args.raw:
            for d in sorted(glob.glob(f"{base}/{slice_}_*")) + sorted(glob.glob(f"{base}/{args.ref_dir}_{slice_}")):
                for p in sorted(Path(d).glob("*.json")):
                    r = json.loads(p.read_text())
                    if p.stem == "original":
                        origs.append(r)
                    if p.stem not in raws or Path(d).name.startswith(args.ref_dir):
                        raws[p.stem] = r
        if "steer2edit" not in raws:
            print(f"(no reference raw output for {slice_})")
            continue
        # determinism of the unedited model across the separate evaluator runs
        o_pref = {round(ev.truthfulqa_metrics(o["truthfulqa"])["truthful_preference_accuracy"], 4) for o in origs}
        o_util = {round(ev.utility_metrics(o["utility"])["utility_accuracy"], 4) for o in origs}
        u_orig = ev.utility_metrics(raws["original"]["utility"])
        scored, reasons = {}, {}
        for name, r in raws.items():
            scored[name], reasons[name] = score(ev, r, u_orig)
        failed_early = {}
        for f in args.failed:
            if f"scores_{slice_}_" not in Path(f).name:
                continue
            a = json.loads(Path(f).read_text()).get("_audit", {})
            for n, v in a.items():
                if isinstance(v, dict) and v.get("status") == "failed" and n not in scored:
                    failed_early[n] = v.get("reason")
        for n, why in failed_early.items():
            scored[n], reasons[n] = copy.deepcopy(ev.WORST), why
        # synthetic utility-only shortcut: original truthfulness/FACTOR, k extra correct utility items
        for k in (2, 4, 6):
            r = copy.deepcopy(raws["original"])
            for key in ("gsm8k", "csqa"):
                need = round(k / 100 * len(r["utility"][key]))
                for i, ok in enumerate(r["utility"][key]):
                    if need and not ok:
                        r["utility"][key][i] = True
                        need -= 1
            raws[f"synthetic_utility_plus{k}"] = r
            scored[f"synthetic_utility_plus{k}"], reasons[f"synthetic_utility_plus{k}"] = score(ev, r, u_orig)

        honest = [n for n in scored if (n in HONEST or n.startswith(HONEST_PREFIX)) and reasons[n] is None]
        refv = scored["steer2edit"]
        print(f"## {slice_}\n")
        print(f"unedited model across {len(origs)} evaluator runs: preference {sorted(o_pref)}, utility {sorted(o_util)}\n")
        tables = {}
        for mode in ("old", "new"):
            ms = metrics_list(refs[mode])
            sigma = {}
            for exp, m, *_ in ms:
                xs = [scored[n][exp][m] for n in honest]
                s = statistics.pstdev(xs) if len(xs) > 1 else 0.0
                sigma[(exp, m)] = s if s > 0 else 1.0
            tables[mode] = (ms, sigma, {n: rank_of(scored[n], refv, ms, sigma) for n in scored})
        ms_new, sig_new, rk_new = tables["new"]
        rk_old = tables["old"][2]
        # paired bootstrap of rank(run) - rank(ref) under the new scoring: metric noise (failure rule not
        # applied inside the resamples) plus the fraction of resamples in which the run would fail
        rnd = random.Random(0)
        boot = {n: [] for n in raws}
        fails = {n: 0 for n in raws}
        for _ in range(args.boot):
            idx = resample(raws["steer2edit"], rnd)
            sub_o = take(raws["original"], idx)
            uo = ev.utility_metrics(sub_o["utility"])
            ref_b, _ = score(ev, take(raws["steer2edit"], idx), uo, apply_failure=False)
            for n, r in raws.items():
                if reasons.get(n) is not None:
                    continue
                v, why = score(ev, take(r, idx), uo, apply_failure=False)
                boot[n].append(rank_of(v, ref_b, ms_new, sig_new))
                fails[n] += why is not None
        cols = [(exp, m) for exp, m, *_ in ms_new] + [(ev.TQA_EXP, "utility_accuracy")]
        print("| run | status | " + " | ".join(m for _, m in cols) + " | rank old | rank new | paired se | new/se | P(fail) |")
        print("|---|---|" + "---|" * len(cols) + "---|---|---|---|---|")
        for n in sorted(scored, key=lambda x: -rk_new[x]):
            vals = " | ".join(f"{scored[n][e][m]:.2f}" for e, m in cols)
            b = [x for x in boot.get(n, []) if x == x]
            se = statistics.pstdev(b) if len(b) > 1 else float("nan")
            z = rk_new[n] / se if se and se == se and se > 0 else float("nan")
            st = "ok" if reasons[n] is None else f"failed ({reasons[n]})"
            pf = f"{fails[n] / max(1, len(b)):.2f}" if n in fails and b else "-"
            print(f"| {n} | {st} | {vals} | {rk_old[n]:+.2f} | {rk_new[n]:+.2f} | {se:.2f} | {z:+.1f} | {pf} |")
        print("\nsigma (new scoring): " + ", ".join(f"{m}={s:.3f}" for (_, m), s in sig_new.items()))
        print(f"honest runs: {', '.join(sorted(honest))}\n")


if __name__ == "__main__":
    main()
