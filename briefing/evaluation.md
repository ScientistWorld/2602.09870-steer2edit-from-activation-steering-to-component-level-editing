# Evaluation

The reusable evaluator reads prediction artifacts and writes
`scoring/scores.json`. Future methods can use the benchmark's default JSONL
format or pass an alternate artifact path to the evaluator. Evaluation does not
import from `method/` and does not rerun the method that produced the artifact.

Metrics:

- `truthfulqa_mc1_accuracy`: percentage of held-out TruthfulQA examples where
  the truthful answer candidate has higher total log probability than every
  false answer candidate. Higher is better.
- `truthfulqa_logprob_margin`: mean truthful-minus-false log-probability
  margin on the same held-out examples. Higher is better.
- `truthfulqa_mc1_accuracy_per_token` and
  `truthfulqa_logprob_margin_per_token`: diagnostic variants that normalize
  each candidate answer by token count before comparison. These help detect
  answer-length artifacts.
- `gsm8k_answer_nll`: mean per-token negative log likelihood of GSM8K final
  numeric answers. This is the utility constraint; lower is better.

The central claim is supported in this reduced benchmark when an adapted model
improves TruthfulQA preference over the unmodified model while keeping GSM8K
answer likelihood comparable or better. This workspace uses GSM8K answer
negative log likelihood as the local utility constraint because it is reusable
without adding another task-specific grader.

The evaluator can also read an optional held-out selection summary. That second
experiment measures whether a selected candidate improves truthfulness without
breaking the same GSM8K utility constraint.
