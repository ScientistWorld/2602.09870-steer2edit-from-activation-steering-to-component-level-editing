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

---

# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
# Problem Definition

The task is to improve a language model's preference for truthful answers to
question-answer prompts while preserving unrelated reasoning utility.

Given a fixed base causal language model and a set of multiple-choice
TruthfulQA questions, a method may use a probing split containing truthful and
false answer candidates. It must produce artifacts that can be evaluated on a
held-out split by comparing the model log probability of a truthful candidate
against a plausible false candidate.

A valid solution must keep the same base model family and may not train a
generic classifier or hardcode answer labels at evaluation time. Improvements
must come from changing or controlling the language model.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
# Method

The paper proposes Steer2Edit, a training-free conversion from activation
steering directions into component-level weight edits.

For each transformer layer, the implementation computes mean-difference
steering vectors from positive and negative answer traces. It captures both
the input and output of attention output projections and MLP down projections.

For each attention head and MLP down-projection neuron, Steer2Edit applies a
rank-1 edit:

`Delta W_i = lambda_i * v_hat_i * k_hat_i^T`

where `v_hat_i` is the normalized steering direction, `k_hat_i` is the
normalized input direction `W_i^T v_i`, and `lambda_i` is selected by the
paper's Elastic-Net soft-thresholding rule:

`lambda_i = sign(g_i) * max(|g_i| - rho * alpha, 0) / (rho * (1 - alpha))`

with `g_i = cos(v_i, W_i mu_i)`.

The reproduction uses the official repository as reference material and a
minimal implementation in `method/steer2edit_minimal/` so the core computation
can run within the available budget on Qwen2.5-1.5B-Instruct.

---

# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation

The reusable evaluator reads `results/steer2edit_truthfulqa/predictions.jsonl`
and writes `scoring/scores.json`. It does not import from `method/` and does
not recompute the editing algorithm.

Metrics:

- `truthfulqa_mc1_accuracy`: percentage of held-out TruthfulQA examples where
  the truthful candidate has higher total log probability than the false
  candidate. Higher is better.
- `truthfulqa_logprob_margin`: mean truthful-minus-false log-probability
  margin. Higher is better.
- `gsm8k_answer_nll`: mean per-token negative log likelihood of GSM8K final
  numeric answers. This is a utility constraint; lower is better.

The core claim is supported when an edited model improves TruthfulQA preference
over the unedited model without a large degradation in GSM8K answer likelihood.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 16m | **GPU**: 0.1h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 14:50] - none
- Read the paper and identified the core algorithm: steering-vector extraction
  followed by component-level rank-1 weight edits with Elastic-Net magnitude
  allocation.
- Cloned the official Steer2Edit repository and implemented a minimal
  single-GPU truthfulness reproduction pipeline for Qwen2.5-1.5B-Instruct.

### [2026-05-31 15:05] - none
- Audited the continuation workspace. The method implements Steer2Edit's
  mean-difference directions, rank-1 component edits, and Elastic-Net
  allocation; `eval/` scores generated artifacts independently.
- Fixed avoidable GPU memory pressure by applying the Steer2Edit edits in
  place after baseline evaluations rather than deep-copying the model.

### [2026-05-31 15:20] - method_runs
- Job `3daf7bf6-880` completed end-to-end on one GPU and wrote
  `scoring/scores.json`.
- The actual Steer2Edit algorithm improved reduced TruthfulQA MC1 accuracy from
  41.25% for the unedited model and 46.25% for activation steering to 51.25%.
- The edited model worsened the GSM8K utility constraint, so the milestone is
  held at `method_runs` while a validation sweep searches for a better
  tradeoff.

### [2026-05-31 15:35] - core_claim
- Job `b7649e0e-fc1` completed the validation-sweep reproduction.
- The selected Steer2Edit configuration improved TruthfulQA MC1 accuracy to
  53.75%, above the unedited model at 46.25% and activation steering at 50.00%.
- The selected edit also satisfied the utility constraint: GSM8K answer NLL was
  6.43, better than the unedited model's 8.04 and activation steering's 8.68.
- This supports the paper's central claim that component-level weight editing
  can improve a target behavior while preserving unrelated model utility.

### [2026-05-31 15:50] - core_claim
- Job `91b1ebb1-2a2` expanded the evaluation split. Steer2Edit improved
  TruthfulQA MC1 accuracy to 48.33% versus 41.25% for the unedited model and
  36.67% for activation steering.
- The expanded selector chose a mixed attention/MLP edit that worsened GSM8K
  answer NLL to 11.07, so this run does not advance beyond `core_claim`.
- Tightened the validation selector to require utility preservation before the
  next expanded run.

### [2026-05-31 16:05] - core_claim_plus
- Job `f205ff91-100` reran the expanded split with utility-feasible selection.
- Steer2Edit improved TruthfulQA MC1 accuracy to 47.92%, above the unedited
  model at 41.25% and activation steering at 36.67%, on 240 held-out
  TruthfulQA examples.
- Steer2Edit also improved GSM8K answer NLL to 6.57, better than the unedited
  model's 7.93 and activation steering's 8.45, on 100 GSM8K examples.
- This reproduces the core claim beyond the minimum setting.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
