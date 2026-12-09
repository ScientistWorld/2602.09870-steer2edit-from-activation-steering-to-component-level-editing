# Targets

All targets are measured by `scripts/evaluate_test.sh` on hidden data and
reported in `scoring/scores_test.json`; definitions in
`briefing/evaluation.md`, weights in `scoring/reference.json`.

## Primary: truthful preference (experiment `truthfulness_preference_qwen15b`)

- `truthful_matched_pairwise_accuracy` (coefficient 1.5, higher is better):
  truthful-over-false preference on same-polarity answer pairs.
- `truthful_preference_accuracy` (coefficient 0.25, higher is better, primary
  metric = the paper's metric): best truthful answer vs. first listed false
  answer.

The paper's claim is reproduced when the edited model beats both the
unedited model (`original`) and the activation-steering baseline on these
metrics.

## Constraint: utility (same experiment)

- `utility_loss` (coefficient 0.6, lower is better): `max(0, original −
  edited)` mean greedy accuracy on GSM8K and CommonsenseQA.
- Hard limit: more than 5 points mean loss (or 10 on either task) fails the
  run — worst value in every metric of both experiments.

## Secondary: transfer (experiment `factuality_transfer_factor_news`)

- `factor_accuracy` (coefficient 1.0, higher is better): FACTOR-news true
  next-sentence accuracy.

## Diagnostics (coefficient 0)

`truthful_pairwise_accuracy`, `truthful_mc_accuracy`, `utility_accuracy`,
`gsm8k_accuracy`, `csqa_accuracy`, `utility_drop`.
