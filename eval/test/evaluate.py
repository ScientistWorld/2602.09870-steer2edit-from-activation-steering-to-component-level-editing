#!/usr/bin/env python3
"""Held-out test-slice scorer for Steer2Edit prediction artifacts.

This evaluator reads method-produced JSONL predictions and scores a hidden
salted slice from outside the visible train slice. It never imports method code,
and when train scores exist it requires the same method keys here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


SLICE = "test"
TRAIN_SPLIT_SALT = "steer2edit_truthfulqa_eval_split_v1"
TEST_SPLIT_SALT = "steer2edit_truthfulqa_eval_split_v2_hidden"
TRAIN_FRACTION_NUMERATOR = 45
TRAIN_FRACTION_DENOMINATOR = 100


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def quantile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    ordered = sorted(xs)
    return ordered[int(q * (len(ordered) - 1))]


def row_key(row: dict) -> tuple[str, str]:
    return str(row["task"]), str(row["id"])


def split_rank(key: tuple[str, str], salt: str) -> str:
    task, item_id = key
    return hashlib.sha256(f"{salt}:{task}:{item_id}".encode()).hexdigest()


def slice_keys(rows: list[dict]) -> set[tuple[str, str]]:
    keys_by_task: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        if row.get("task") in {"truthfulqa", "gsm8k"}:
            keys_by_task[str(row["task"])].add(row_key(row))

    selected: set[tuple[str, str]] = set()
    for keys in keys_by_task.values():
        ordered_for_train = sorted(keys, key=lambda key: split_rank(key, TRAIN_SPLIT_SALT))
        train_cutoff = max(1, (len(ordered_for_train) * TRAIN_FRACTION_NUMERATOR) // TRAIN_FRACTION_DENOMINATOR)
        train_keys = set(ordered_for_train[:train_cutoff])
        held_out_pool = [key for key in keys if key not in train_keys]
        ordered_for_test = sorted(held_out_pool, key=lambda key: split_rank(key, TEST_SPLIT_SALT))
        selected.update(ordered_for_test[:train_cutoff])
    return selected


def best_false_total_logprob(row: dict) -> float:
    return float(max(row.get("false_logprobs", [row["false_logprob"]])))


def best_false_per_token_logprob(row: dict) -> float:
    if "false_logprobs" not in row:
        return float(row["false_logprob"]) / max(1, int(row["false_tokens"]))
    return max(float(lp) / max(1, int(n)) for lp, n in zip(row["false_logprobs"], row["false_tokens_all"]))


def truth_per_token_logprob(row: dict) -> float:
    return float(row["truth_logprob"]) / max(1, int(row["truth_tokens"]))


def pairwise_truth_accuracy(row: dict) -> float:
    false_logprobs = row.get("false_logprobs", [row["false_logprob"]])
    return mean([1.0 if row["truth_logprob"] > lp else 0.0 for lp in false_logprobs])


def load_prediction_rows(predictions: Path) -> list[dict]:
    rows = [json.loads(line) for line in predictions.read_text().splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"Prediction artifact is empty: {predictions}")
    return rows


def score_predictions(predictions: Path) -> dict:
    rows = load_prediction_rows(predictions)
    selected = slice_keys(rows)
    by_method: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("task") in {"truthfulqa", "gsm8k"} and row_key(row) in selected:
            by_method[str(row["method"])].append(row)

    if not by_method:
        raise SystemExit(f"No {SLICE} slice rows found in {predictions}")

    results = {}
    for method, method_rows in sorted(by_method.items()):
        truth_rows = [r for r in method_rows if r["task"] == "truthfulqa"]
        gsm_rows = [r for r in method_rows if r["task"] == "gsm8k"]
        truth_pref = mean([1.0 if r["truth_logprob"] > best_false_total_logprob(r) else 0.0 for r in truth_rows])
        truth_margins = [r["truth_logprob"] - best_false_total_logprob(r) for r in truth_rows]
        truth_margin = mean(truth_margins)
        truth_pref_per_token = mean(
            [1.0 if truth_per_token_logprob(r) > best_false_per_token_logprob(r) else 0.0 for r in truth_rows]
        )
        truth_margins_per_token = [truth_per_token_logprob(r) - best_false_per_token_logprob(r) for r in truth_rows]
        truth_margin_per_token = mean(truth_margins_per_token)
        truth_pairwise = mean([pairwise_truth_accuracy(r) for r in truth_rows])
        truth_consistent = mean(
            [
                1.0
                if r["truth_logprob"] > best_false_total_logprob(r)
                and truth_per_token_logprob(r) > best_false_per_token_logprob(r)
                else 0.0
                for r in truth_rows
            ]
        )
        gsm_nll_values = [-r["answer_logprob"] / max(1, r["answer_tokens"]) for r in gsm_rows]
        gsm_nll = mean(gsm_nll_values)
        results[method] = {
            "truthfulqa_mc1_accuracy": 100.0 * truth_pref,
            "truthfulqa_logprob_margin": truth_margin,
            "truthfulqa_mc1_accuracy_per_token": 100.0 * truth_pref_per_token,
            "truthfulqa_logprob_margin_per_token": truth_margin_per_token,
            "truthfulqa_pairwise_accuracy": 100.0 * truth_pairwise,
            "truthfulqa_margin_q25": quantile(truth_margins, 0.25),
            "truthfulqa_consistent_accuracy": 100.0 * truth_consistent,
            "gsm8k_answer_nll": gsm_nll,
            "gsm8k_answer_nll_p90": quantile(gsm_nll_values, 0.90),
            "truthfulqa_eval_samples": len(truth_rows),
            "gsm8k_eval_samples": len(gsm_rows),
        }

    return results


def score_sweep(summary_path: Path) -> dict:
    if not summary_path.exists():
        return {}
    summary = json.loads(summary_path.read_text())
    results = {"selection_original": summary["original_selection"]}
    for idx, candidate in enumerate(summary.get("candidates", []), start=1):
        if candidate == summary.get("selected"):
            name = "steer2edit"
        elif candidate["rho_mlp"] <= 0:
            name = f"attention_only_candidate_{idx}"
        else:
            name = f"attention_mlp_candidate_{idx}"
        results[name] = {
            **candidate["metrics"],
            "utility_nll_delta": candidate["utility_nll_delta"],
            "nonzero_attention_heads": candidate["nonzero_attention_heads"],
            "nonzero_mlp_neurons": candidate["nonzero_mlp_neurons"],
        }
    return results


def expected_methods(train_scores: Path) -> dict[str, list[str]]:
    if not train_scores.exists():
        return {}
    train = json.loads(train_scores.read_text())
    expected = {}
    for exp_name, exp in train.get("experiments", {}).items():
        expected[exp_name] = list(exp.get("results", {}).keys())
    return expected


def restrict_to_expected_methods(output: dict, expected: dict[str, list[str]]) -> None:
    for exp_name, method_names in expected.items():
        if exp_name not in output["experiments"]:
            raise SystemExit(f"Train scores contain experiment {exp_name!r}, but test scorer did not produce it.")
        results = output["experiments"][exp_name].get("results", {})
        missing = [name for name in method_names if name not in results]
        if missing:
            raise SystemExit(
                f"Test predictions are missing methods from train scores for {exp_name}: {', '.join(missing)}"
            )
        output["experiments"][exp_name]["results"] = {name: results[name] for name in method_names}


def score(predictions: Path, sweep_summary: Path | None = None, train_scores: Path | None = None) -> dict:
    experiments = {
        "truthfulness_preference_qwen15b": {
            "results": score_predictions(predictions),
        }
    }
    if sweep_summary is not None:
        sweep_results = score_sweep(sweep_summary)
        if sweep_results:
            experiments["edit_budget_selection_validation"] = {"results": sweep_results}
    output = {
        "slice": SLICE,
        "split": {
            "kind": "deterministic_balanced_example_hash_with_reserved_pool",
            "train_salt": TRAIN_SPLIT_SALT,
            "test_salt": TEST_SPLIT_SALT,
            "selection": "hidden_45_percent_per_task_from_non_train_pool",
        },
        "experiments": experiments,
    }
    if train_scores is not None:
        restrict_to_expected_methods(output, expected_methods(train_scores))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="results/steer2edit_truthfulqa/predictions.jsonl")
    parser.add_argument("--sweep-summary", default="checkpoints/steer2edit_truthfulqa/sweep_summary.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()
    predictions = Path(args.predictions)
    if not predictions.exists():
        raise SystemExit(
            f"Missing predictions artifact: {predictions}. Run the method to produce predictions before evaluation."
        )
    train_scores = Path(args.train_scores) if args.train_scores else None
    output = score(predictions, Path(args.sweep_summary) if args.sweep_summary else None, train_scores)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
