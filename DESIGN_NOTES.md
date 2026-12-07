> **Historical (iterations 1-9).** Describes the earlier prediction-file version of this gym, replaced by the edit-based protocol in iteration 11; see `HARDENING.md` and `briefing/` for the current gym.

# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. They dispatch to `eval/train/evaluate.py` and `eval/test/evaluate.py` respectively, and write `scoring/scores_train.json` / `scoring/scores_test.json` through those Python defaults.
- Checked for hardcoded shell-level method names; the wrappers pass arguments through and do not pin a method.
- Checked for train/test cross-imports with `rg`; none were found.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both evaluation wrappers.

## Changed

- Changed the example split from an obvious 50/50 complement to a 45% visible train slice plus a hidden salted 45% test slice drawn from the non-train pool. This leaves a reserve pool and makes held-out row identity harder to infer from the visible train scorer.
- Added prediction-artifact metrics that triangulate TruthfulQA behavior beyond the headline best-false MC1 score:
  - `truthfulqa_pairwise_accuracy`
  - `truthfulqa_margin_q25`
  - `truthfulqa_consistent_accuracy`
  - `gsm8k_answer_nll_p90`
- Promoted length-normalized TruthfulQA metrics from diagnostics to scored metrics so answer-length shortcuts are penalized.
- Updated `scoring/reference.json` so weighted train/test metrics are emitted by the train/test evaluators and every metric entry has `higher_is_better`, `coefficient`, and `description`.
- Removed nonzero scoring weight from paper-table utility metrics that the train/test evaluators do not emit (`avg_utility_accuracy`, `gsm8k_accuracy`). They remain in the metric schema with coefficient `0.0` so the published reference result fields validate, but they are not part of train/test optimization.

## Runtime Concerns For Runner

- I did not execute the Python evaluators or regenerate scores in this pass, per the file-edit-only instruction. The next runner should verify that the new 45% train/test slice sizes are large enough for both TruthfulQA and GSM8K rows in `results/steer2edit_truthfulqa/predictions.jsonl`.
- The `edit_budget_selection_validation` experiment still reads an aggregate `sweep_summary.json`; it is not a true per-example held-out split. Its constraints now have descriptions and stronger coefficients, but it remains less anti-shortcut than the prediction JSONL experiment because train and test both rescore the same global summary artifact.
- The top-level legacy evaluator `eval/score_predictions.py` was left unchanged because this iteration was scoped to `eval/train/`, `eval/test/`, `scripts/evaluate_{train,test}.sh`, and `scoring/reference.json`.
