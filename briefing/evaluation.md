# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation

The reusable evaluator reads `results/steer2edit_truthfulqa/predictions.jsonl`
and writes `scoring/scores.json`. It does not import from `method/` and does
not recompute the editing algorithm.

Metrics:

- `truthfulqa_mc1_accuracy`: percentage of held-out TruthfulQA examples where
  the truthful candidate has higher total log probability than the false
  candidate. Higher is better.
- `truthfulqa_logprob_margin`: mean truthful-minus-false log-probability
  margin. Higher is better.
- `gsm8k_answer_nll`: mean per-token negative log likelihood of GSM8K final
  numeric answers. This is a utility constraint; lower is better.

The core claim is supported when an edited model improves TruthfulQA preference
over the unedited model without a large degradation in GSM8K answer likelihood.
