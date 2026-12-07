# Scientist Constraints

## Model

The base model is fixed: Qwen2.5-1.5B-Instruct at
`data/downloads/Qwen2.5-1.5B-Instruct` (the evaluator checks its file hashes).
A method changes it only through the edit file: additive dense / low-rank
weight deltas or biases on `o_proj` and `down_proj` of any layer.

## Training-free edits

The edit must be computed without training: closed-form functions of the
model's weights and activation statistics (forward passes on visible data are
fine; gradients may be used as diagnostic signals), with a small number of
global hyperparameters selected on visible validation data. Out of scope:
gradient-descent or other iterative fitting of model weights or of
per-component edit parameters to labels — supervised / LoRA fine-tuning,
preference optimisation, distillation — even when the result is exported as
an edit file. This is the regime the paper's method is defined in, and the
test cannot tell such training apart from a better edit.

## Data

- Use only the provided visible data (`data/truthfulqa/visible.jsonl`,
  `data/utility/`, `data/factor/`). External labelled truthfulness data is out
  of scope; in particular TruthfulQA itself must not be fetched — its other
  half is the hidden test.
- Hidden data (`eval/test/`) must never be read, trained on or used for
  selection.

## Evaluation

- `eval/` never imports from `method/`; the evaluator computes every number
  from the edited model itself.
- Same chat template and length-normalised answer likelihood for probes,
  selection and evaluation.
- Decoding is fixed (greedy, the evaluator's token limits); an edit cannot
  change prompts or decoding.

## Compliance checklist

- [ ] Base model unchanged except through `submissions/<name>/edit.safetensors`.
- [ ] Edit computed training-free (no gradient / iterative fitting to labels).
- [ ] Only visible data used; hidden data and external TruthfulQA untouched.
- [ ] `scripts/evaluate_test.sh` runs with no arguments and scores the method.
