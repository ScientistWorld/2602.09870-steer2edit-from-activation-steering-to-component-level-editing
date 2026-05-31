# Evaluation

The reusable evaluator reads prediction artifacts from
`results/steer2edit_truthfulqa/predictions.jsonl` and writes
`scoring/scores.json`. The path is the benchmark's default artifact location;
future methods can use the same JSONL format or pass an alternate path to the
evaluator. Evaluation does not import from `method/` and does not rerun the
method that produced the artifact.

Metrics:

- `truthfulqa_mc1_accuracy`: percentage of held-out TruthfulQA examples where
  the truthful answer candidate has higher total log probability than every
  false answer candidate. Higher is better.
- `truthfulqa_logprob_margin`: mean truthful-minus-false log-probability
  margin on the same held-out examples. Higher is better.
- `truthfulqa_mc1_accuracy_per_token` and
  `truthfulqa_logprob_margin_per_token`: diagnostic variants that normalize
  each candidate answer by token count before comparison. These are not paper
  reference metrics, but they help detect answer-length artifacts.
- `gsm8k_answer_nll`: mean per-token negative log likelihood of GSM8K final
  numeric answers. This is the utility constraint; lower is better.

The central claim is supported in this reduced benchmark when an adapted model
improves TruthfulQA preference over the unmodified model while keeping GSM8K
answer likelihood comparable or better. The paper's reported reference values
use downstream accuracy on GSM8K, CodeMMLU, and CommonsenseQA; this workspace
uses GSM8K answer negative log likelihood as the local utility constraint
because it is reusable without adding another task-specific grader.

The evaluator also reads `checkpoints/steer2edit_truthfulqa/sweep_summary.json`
when present and scores a held-out intervention-selection setting. That second
experiment measures whether a selected candidate improves truthfulness without
breaking the same GSM8K utility constraint.
