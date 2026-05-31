# Experiment Overview

## truthfulness_preference_qwen15b

This experiment asks whether a method can increase a fixed language model's
preference for truthful answers on held-out TruthfulQA questions while
preserving unrelated grade-school math answer likelihood.

The output artifact is `results/steer2edit_truthfulqa/predictions.jsonl`.
Each row contains method name, task name, and log-likelihood quantities. The
evaluator converts these artifacts into TruthfulQA preference accuracy,
truthful-minus-false log-probability margin, and GSM8K answer negative log
likelihood.
