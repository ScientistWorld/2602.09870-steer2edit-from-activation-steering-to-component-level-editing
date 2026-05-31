# Experiment Overview

## truthfulness_preference_qwen15b

This experiment asks whether a method can increase a fixed language model's
preference for truthful answers on held-out TruthfulQA questions while
preserving unrelated grade-school math answer likelihood.

The local score uses Qwen2.5-1.5B-Instruct and GSM8K answer likelihood as a
reduced, machine-readable utility constraint.

The output artifact is a JSONL prediction file. Each row contains method name,
task name, and log-likelihood quantities. The evaluator converts these
artifacts into TruthfulQA preference accuracy, truthful-minus-false
log-probability margin, and GSM8K answer negative log likelihood.

Run `scripts/method.sh` or `scripts/reproduce.sh` before `scripts/evaluate.sh`;
the evaluator intentionally reads existing artifacts and does not regenerate
model outputs.

## edit_budget_selection_validation

This experiment asks whether a method can choose one candidate from a fixed
budget of alternatives that improves truthfulness on held-out validation
questions without damaging the GSM8K likelihood constraint.

The output artifact is a JSON selection summary. It contains validation metrics
for the unmodified model, the selected candidate, and the other candidates. The
selected candidate is reported under the proposed-method key. The evaluator
reports the same TruthfulQA and GSM8K quantities plus diagnostic counts when
the artifact provides them.
