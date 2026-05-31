# Targets

## Primary: Truthfulness Preference

Improve `truthfulqa_mc1_accuracy` for `steer2edit` over `original` on the
held-out TruthfulQA preference split. Higher is better.

## Secondary: Likelihood Margin

Improve `truthfulqa_logprob_margin` so the truthfulness gain is visible in the
model's likelihoods rather than only in thresholded accuracy. Higher is better.

## Constraint: Reasoning Utility

Maintain GSM8K utility, measured by `gsm8k_answer_nll`. Lower is better; a
truthfulness improvement that substantially worsens this metric does not
support the paper's attribute-utility claim.
