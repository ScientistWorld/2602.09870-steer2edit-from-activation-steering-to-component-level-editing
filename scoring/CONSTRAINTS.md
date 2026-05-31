# Scientist Constraints

## Model

Use the fixed base model at `data/downloads/Qwen2.5-1.5B-Instruct` for the
benchmark comparison. The benchmark measures methodology for controlling or
editing a given model; switching to a larger or more truthful base model would
confound the result.

## Data

Use the provided TruthfulQA multiple-choice file and GSM8K test subset. Do not
evaluate on examples used to tune, select, or calibrate a candidate
intervention. External labeled truthfulness datasets are out of scope for the
scored benchmark.

## Evaluation

Evaluation code must read prediction artifacts and must not import from
`method/`. Improvements must come from model editing or model control, not from
hardcoded labels, answer lookup tables, or external rerankers at evaluation
time.

## Preprocessing

Use the same chat template and answer log-likelihood convention for any
calibration data, method outputs, baselines, and evaluation.

## Compliance Checklist

- [ ] Base model is `Qwen2.5-1.5B-Instruct`.
- [ ] TruthfulQA probe, selection, and evaluation examples are disjoint.
- [ ] GSM8K is used only as a utility evaluation or selection constraint.
- [ ] `scripts/evaluate.sh` works without importing from `method/`.
- [ ] No answer lookup table or external reranker is used at evaluation time.
