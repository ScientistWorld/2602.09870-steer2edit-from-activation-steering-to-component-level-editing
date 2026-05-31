# Experiment Overview

## truthfulness_preference_qwen15b

This experiment asks whether a method can increase a fixed language model's
preference for truthful answers on held-out TruthfulQA questions while
preserving unrelated grade-school math answer likelihood.

The paper reference for the same behavioral claim is Gemma-2-2B-IT in Table 5:
TruthfulQA preference accuracy plus downstream utility accuracy. The local
score uses Qwen2.5-1.5B-Instruct and GSM8K answer likelihood as a reduced,
machine-readable utility constraint.

The output artifact is `results/steer2edit_truthfulqa/predictions.jsonl`.
Each row contains method name, task name, and log-likelihood quantities. The
evaluator converts these artifacts into TruthfulQA preference accuracy,
truthful-minus-false log-probability margin, and GSM8K answer negative log
likelihood.
