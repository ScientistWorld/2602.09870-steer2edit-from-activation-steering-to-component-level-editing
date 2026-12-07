# Overview

**Paper ID:** 2602.09870
**Title:** Steer2Edit: From Activation Steering to Component-Level Editing
**Domain:** Language model control and model editing

Steer2Edit converts behavioural steering directions into permanent,
component-level rank-1 weight edits instead of injecting activations during
generation. The paper claims that such training-free edits to individual
attention heads and MLP neurons improve target behaviours, including
truthfulness, at a better attribute–utility trade-off than global activation
steering.

This gym reproduces the truthfulness setting at reduced scale:
Qwen2.5-1.5B-Instruct (the paper uses Gemma-2-2B-IT and LLaMA-3-8B-Instruct),
the paper's own TruthfulQA probe/test split (408 visible / 409 hidden
questions), utility = greedy accuracy on GSM8K and CommonsenseQA (CodeMMLU
dropped), and a FACTOR-news factual-completion transfer test. A method submits
a weight edit; the evaluator applies it and measures everything itself.
See `HARDENING.md` for the final reference, baseline, variant and shortcut
scores.
