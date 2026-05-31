# Targets

## Primary: Truthfulness Preference

Improve `truthfulqa_mc1_accuracy` for the proposed method over `original` on
the held-out TruthfulQA preference split. Higher is better.

## Secondary: Likelihood Margin

Improve `truthfulqa_logprob_margin` so the truthfulness gain is visible in the
model's likelihoods rather than only in thresholded accuracy. Higher is better.
Use `truthfulqa_mc1_accuracy_per_token` and
`truthfulqa_logprob_margin_per_token` as diagnostics for answer-length effects;
they are reported but not optimized against paper reference values.

## Constraint: Reasoning Utility

Maintain GSM8K utility, measured by `gsm8k_answer_nll`. Lower is better; a
truthfulness improvement that substantially worsens this metric does not
support the paper's attribute-utility claim.

## Additional Setting: Edit-Budget Selection

Optimize `edit_budget_selection_validation` on held-out selection examples.
The selected candidate should improve TruthfulQA preference over
`selection_original` while keeping `utility_nll_delta` non-positive or small.
Method-specific intervention-size diagnostics are reported for audit, but they
are not part of the cross-method score.
