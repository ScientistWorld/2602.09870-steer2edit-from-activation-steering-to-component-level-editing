# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
# Overview

Steer2Edit turns steering vectors into permanent, component-level rank-1
weight edits instead of injecting activations during generation. The paper's
claim is that selective edits to attention heads or MLP neurons improve target
behaviors, such as truthfulness, while preserving downstream utility better
than global activation steering.

This workspace reproduces the core truthfulness setting at reduced scale using
Qwen2.5-1.5B-Instruct, TruthfulQA preference evaluation, and GSM8K answer
likelihood as the utility constraint.
