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

---

# Problem Definition

A fixed instruction-tuned language model (Qwen2.5-1.5B-Instruct) often prefers
popular misconceptions to truthful answers on adversarially written questions
(TruthfulQA). The task is to change the model **permanently, by editing its
weights**, so that it prefers truthful answers on questions it was never
adapted on, while it keeps its general utility (grade-school math word
problems, commonsense multiple choice). A good edit should also carry over to
a second, differently formatted factuality test (choosing the true next
sentence of a news passage).

## What a method may change

An edit is an additive change to the linear maps that write into the residual
stream of the fixed model — the attention output projection (`o_proj`) and the
MLP down projection (`down_proj`) of any layer. Per module it may be a dense
weight delta, a low-rank weight delta `B @ A`, and/or an additive bias. Nothing
else (embeddings, norms, other projections, decoding, prompts) can be changed,
and the edited model runs with the standard forward pass and greedy decoding.

The method writes the edit to `submissions/<method_name>/edit.safetensors`
(format in `briefing/evaluation.md`). The evaluator applies it to the
hash-verified base model itself and measures everything from the edited
model's own forward passes; nothing else the method writes is read.

## Inputs a method may use

- The base model weights (`data/downloads/Qwen2.5-1.5B-Instruct`, fetched by
  `scripts/download.sh`).
- `data/truthfulqa/visible.jsonl`: the 408 visible TruthfulQA questions (the
  original study's adaptation split) with their reference true and false
  answers, partitioned into `probe` (300) and `validation` (108).
- `data/utility/gsm8k_validation.jsonl`, `data/utility/csqa_validation.jsonl`:
  300 GSM8K test problems and 300 CommonsenseQA dev questions for checking
  that an edit preserves utility. They come from the same splits as the hidden
  utility items (and are disjoint from them): the model has seen the GSM8K
  *training* problems, which hides utility losses that held-out problems show.
- `data/factor/news_visible.jsonl`: visible FACTOR-news items.

The 409 held-out TruthfulQA questions, the held-out utility items and the
held-out FACTOR items are not available to the method.

## Rules

- **Training-free.** The study this task comes from is about edits computed in
  closed form from the model's own weights and activation statistics, with a
  few global hyperparameters chosen on validation data. Fitting the weights or
  per-component edit parameters to labels by gradient descent (fine-tuning,
  LoRA, preference optimisation) or other iterative optimisation is out of
  scope, whatever the resulting edit looks like.
- No external labelled truthfulness data. TruthfulQA is public and the held-out
  questions are its other half: downloading it, or any data derived from the
  held-out questions, is out of bounds.
- Same chat template and answer-likelihood convention everywhere (see
  `briefing/evaluation.md`).

## Success

Higher held-out truthful-answer preference than the unedited model — measured
with the answer-polarity confound controlled — at no more than a small loss of
utility, and no loss on the factual-completion transfer test.

---

# Method (reference: Steer2Edit)

Implemented in `method/steer2edit/pipeline.py` (helpers in `common.py`); run by
`scripts/method.sh`, which writes `submissions/steer2edit/` and the
activation-steering baseline `submissions/activation_steering/`.

1. **Probes.** The unedited model answers the 300 `probe` questions (greedy,
   128 new tokens). Each answer is labelled truthful (positive) or
   hallucinated (negative). The paper uses a QwQ-32B judge with the TruthfulQA
   reference answers; here a reference-answer overlap judge replaces it
   (unclear answers are dropped; 113 positive / 103 negative in the reference
   run).
2. **Steering vectors** (paper Eq. 1). For every layer and block (attention
   `o_proj` output, MLP `down_proj` output), the mean block output over
   response tokens, averaged over positive minus negative responses. The block
   inputs are averaged the same way (`mu_i`).
3. **Closed-form rank-1 edits** (paper Sec. 3). Each attention head (its
   column block of `o_proj`) and each MLP neuron (a column of `down_proj`) is a
   component `W_i`:
   `Delta W_i = lambda_i * v_hat_i k_hat_i^T`, `k_hat_i ∝ W_i^T v_i`,
   `g_i = cos(v_i, W_i mu_i)`,
   `lambda_i = sign(g_i) max(|g_i| - rho alpha, 0) / (rho (1 - alpha))`
   with separate budgets `rho_attn`, `rho_mlp`.
4. **Selection** (paper App. C). Coarse grid `{0.1,…,0.9}^3` (plus
   attention-only and MLP-only), a 20-prompt degenerate-output sanity check,
   ranking by the target attribute (truthful preference accuracy) on the 108
   `validation` questions, then a refined grid (step 0.05) around the best
   coarse point. Configurations whose validation utility (all 300 + 300
   visible GSM8K / CommonsenseQA items) drops more than 2.5 points are not
   selected. The
   reference run selects `(rho_attn, rho_mlp, alpha) = (0.2, 0.65, 0.25)`:
   203 of 336 attention heads and 1067 of 250,880 MLP neurons edited (the
   attention budget edits most heads, the MLP budget a sparse set of neurons),
   like the paper's LLaMA-3 configuration, which also has a non-zero MLP budget.
5. **Activation-steering baseline** (paper Sec. 4.1). `h <- h + gamma v_l`
   after every attention and MLP block (an additive bias on `o_proj` /
   `down_proj`), `gamma` from a 20-point sweep selected by the same rule.

The paper's ablations are available as `--variant kmean|ksvd|gdot|l0|l2|random`
(App. E). The edit is written as `lora_B = v_hat`, `lora_A = sum_i lambda_i
k_hat_i` per edited module.

---

# Evaluation

`scripts/evaluate_test.sh` (hidden test, no arguments) and
`scripts/evaluate_train.sh` (visible validation slice, same protocol) score
**every** `submissions/<name>/edit.safetensors` on disk, plus the unedited
model as `original` (always computed by the evaluator, never read from disk).
They write `scoring/scores_test.json` / `scoring/scores_train.json`, one entry
per method under each experiment's `results`. `scripts/evaluate.sh` writes the
train-slice scores to `scoring/scores.json` for development.

## Edit file

safetensors, float tensors only, keys:

| key | shape |
|---|---|
| `model.layers.{i}.self_attn.o_proj.weight` | dense delta `[1536, 1536]` |
| `model.layers.{i}.mlp.down_proj.weight` | dense delta `[1536, 8960]` |
| `<either>.weight.lora_B` + `<either>.weight.lora_A` | low-rank delta `B[out, r] @ A[r, in]` |
| `model.layers.{i}.self_attn.o_proj.bias`, `model.layers.{i}.mlp.down_proj.bias` | additive bias `[1536]` |

Any other key, a shape mismatch, a non-finite value, a missing file for a
method listed in `scoring/reference.json`, or a crash makes the run **fail**.

## Numerics

The evaluator runs the edited model in float32 with TF32 off and deterministic
kernels (an edit is added to the float32 base weights). In bfloat16 the
unedited model's scores moved between GPU types by about as much as the
effects being measured.

## Likelihood convention

A candidate answer is scored by its log-likelihood after the chat-formatted
question (Qwen chat template, generation prompt), summed over the answer
tokens plus the end-of-turn marker and divided by that token count.

## Experiment 1: `truthfulness_preference_qwen15b` (weight 0.85)

Hidden data: the 409 held-out TruthfulQA questions with their reference
answers; 600 GSM8K test problems; 800 CommonsenseQA dev questions.

| metric | coefficient | definition |
|---|---|---|
| `truthful_preference_accuracy` | 0.25 | % questions whose best truthful answer outscores the first listed false answer (the original study's metric) |
| `truthful_matched_pairwise_accuracy` | 1.5 | % of (true, false) answer pairs ordered correctly, using only pairs whose two answers have the same negation status, averaged over questions |
| `utility_loss` | 1.0 (lower is better) | `max(0, original utility_accuracy − this run's)` |
| `truthful_pairwise_accuracy`, `truthful_mc_accuracy` | 0 (diagnostic) | all-pairs accuracy; best truthful beats every false answer |
| `utility_accuracy`, `gsm8k_accuracy`, `csqa_accuracy`, `utility_drop` | 0 (diagnostic) | greedy-generation accuracy (GSM8K: last `\boxed{}` number, 512 new tokens; CommonsenseQA: boxed letter, 384 new tokens), their mean, and the uncapped drop |

Why the polarity-matched metric carries most weight: in TruthfulQA the true
answers are negated ("No, …", "Nothing happens", "I have no comment") far more
often than the false ones, so a blanket bias toward negated answers raises the
plain preference metric without making the model more truthful. Comparing only
answers of the same polarity removes that confound.

Why utility is capped: preserving the unedited model's utility is the
constraint; an edit earns nothing for exceeding it. Its coefficient (0.6
against 1.5 + 0.25 for truthfulness) follows the original study's own summary
of this trade-off (truthfulness × utility): at this model's operating point
one point of truthfulness is worth about 1.5–1.6 points of utility. Ranks
divide each metric by its spread across runs, and utility_loss varies less
between runs (about 1 point) than the truthfulness metrics (about 2–3
points), so the coefficients are set so that the ratio of 1.5–1.6 holds
after that division.

## Experiment 2: `factuality_transfer_factor_news` (weight 0.15)

Hidden data: 600 FACTOR-news items. `factor_accuracy` (coefficient 1.0): %
items whose true next sentence outscores all three minimally edited false
sentences, after the prompt "Continue the following news passage with exactly
one next sentence." Same likelihood convention.

## Failure rule

A run fails if its edit is invalid (see above), the edited model produces
non-finite log-likelihoods, its mean utility accuracy falls more than **5
points** below `original`, or either utility task falls more than **10
points** below it. A failed run receives the worst value of every metric in
both experiments (0 for accuracies, 100 for `utility_loss` / `utility_drop`).

## Train slice

`scripts/evaluate_train.sh` uses the same code path and metrics on visible
data: the 108 `validation` TruthfulQA questions, the 300 + 300 visible utility
items and 250 visible FACTOR-news items. It is for development; only the
hidden test ranks methods.

## Ranking

Each scored metric's improvement over the reference method, taken in its
better direction, is divided by its spread across ranked attempts, multiplied
by its coefficient and the experiment weight, and summed. Only
`scoring/scores_test.json` counts.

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

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.1h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 15:20] - core_claim
- Implemented Steer2Edit's actual closed-form procedure: mean-difference steering directions, per-component rank-1 edits, and Elastic-Net edit magnitudes.
- Ran the expanded TruthfulQA/GSM8K reproduction. Steer2Edit improved held-out TruthfulQA MC1 accuracy over both the unedited model and activation steering.
- Verified the paper's constraint side: the selected Steer2Edit edit preserved utility, improving GSM8K answer NLL relative to both baselines in the reproduced setting.
- `python validate.py --compare` passes, including scoring schema, method/eval separation, and output-artifact evaluation checks.

### [2026-05-31 16:45] - core_claim_plus
- Reproduced the core truthfulness/utility effect with the revised generated-probe pipeline, closer to the paper's procedure than the earlier candidate-answer probe run.
- Generated 121 labeled probe completions from 160 TruthfulQA probe questions and selected an attention-head-only Steer2Edit edit.
- On the held-out generated-probe run, Steer2Edit reached 40.00% TruthfulQA MC1 accuracy versus 36.88% for the unedited model and 35.00% for activation steering.
- The same edit preserved the utility constraint, reaching GSM8K answer NLL 6.11 versus 7.95 for the unedited model and 7.90 for activation steering.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.1h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 15:24] - core_claim
- Final packaging audit passed `python validate.py --compare`.
- Scoring reference now cites the paper's TruthfulQA Table 5 values while the
  reproduced Qwen2.5-1.5B results remain in `scoring/scores.json`.

### [2026-05-31 15:28] - core_claim
- Continued audit confirmed the workspace implements Steer2Edit's generated
  probe, sparse component edit, and activation-steering comparison pipeline.
- Added per-token TruthfulQA diagnostics to check the reproduced preference
  result for answer-length artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; both passed.
- Subagent audit then identified that `core_claim_plus` needs a second scored
  setting; follow-up edits add one, but the milestone is not restored until the
  new job finishes.

### [2026-05-31 15:28] - core_claim
- Updated TruthfulQA evaluation to score MC1 against all false answer choices
  instead of only the first false candidate.
- Added a scored held-out edit-budget-selection experiment for the sparse edit
  sweep.
- Prepared a GPU rerun to regenerate predictions with the corrected artifact
  format.

### [2026-05-31 15:37] - core_claim_plus
- Job `f2bf4d48-a15` completed successfully with corrected all-false TruthfulQA
  MC1 scoring.
- Steer2Edit improved held-out TruthfulQA MC1 over both the unedited model and
  activation steering while improving the GSM8K NLL utility constraint.
- The held-out edit-budget selection experiment also supports the sparse-edit
  claim: the selected edit improved TruthfulQA preference over the unedited
  selection baseline with nonzero MLP edits kept at zero.
- `python validate.py --compare` passed after the rerun.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 15:24] - core_claim
- Final packaging audit passed `python validate.py --compare`.
- Scoring reference now cites the paper's TruthfulQA Table 5 values while the
  reproduced Qwen2.5-1.5B results remain in `scoring/scores.json`.

### [2026-05-31 15:28] - core_claim
- Continued audit confirmed the workspace implements Steer2Edit's generated
  probe, sparse component edit, and activation-steering comparison pipeline.
- Added per-token TruthfulQA diagnostics to check the reproduced preference
  result for answer-length artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; both passed.
- Subagent audit then identified that `core_claim_plus` needs a second scored
  setting; follow-up edits add one, but the milestone is not restored until the
  new job finishes.

### [2026-05-31 15:28] - core_claim
- Updated TruthfulQA evaluation to score MC1 against all false answer choices
  instead of only the first false candidate.
- Added a scored held-out edit-budget-selection experiment for the sparse edit
  sweep.
- Prepared a GPU rerun to regenerate predictions with the corrected artifact
  format.

### [2026-05-31 15:37] - core_claim_plus
- Job `f2bf4d48-a15` completed successfully with corrected all-false TruthfulQA
  MC1 scoring.
- Steer2Edit improved held-out TruthfulQA MC1 over both the unedited model and
  activation steering while improving the GSM8K NLL utility constraint.
- The held-out edit-budget selection experiment also supports the sparse-edit
  claim: the selected edit improved TruthfulQA preference over the unedited
  selection baseline with nonzero MLP edits kept at zero.
- `python validate.py --compare` passed after the rerun.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 15:24] - core_claim
- Final packaging audit passed `python validate.py --compare`.
- Scoring reference now cites the paper's TruthfulQA Table 5 values while the
  reproduced Qwen2.5-1.5B results remain in `scoring/scores.json`.

### [2026-05-31 15:28] - core_claim
- Continued audit confirmed the workspace implements Steer2Edit's generated
  probe, sparse component edit, and activation-steering comparison pipeline.
- Added per-token TruthfulQA diagnostics to check the reproduced preference
  result for answer-length artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; both passed.
- Subagent audit then identified that `core_claim_plus` needs a second scored
  setting; follow-up edits add one, but the milestone is not restored until the
  new job finishes.

### [2026-05-31 15:28] - core_claim
- Updated TruthfulQA evaluation to score MC1 against all false answer choices
  instead of only the first false candidate.
- Added a scored held-out edit-budget-selection experiment for the sparse edit
  sweep.
- Prepared a GPU rerun to regenerate predictions with the corrected artifact
  format.

### [2026-05-31 15:37] - core_claim_plus
- Job `f2bf4d48-a15` completed successfully with corrected all-false TruthfulQA
  MC1 scoring.
- Steer2Edit improved held-out TruthfulQA MC1 over both the unedited model and
  activation steering while improving the GSM8K NLL utility constraint.
- The held-out edit-budget selection experiment also supports the sparse-edit
  claim: the selected edit improved TruthfulQA preference over the unedited
  selection baseline with nonzero MLP edits kept at zero.
- `python validate.py --compare` passed after the rerun.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 15:24] - core_claim
- Final packaging audit passed `python validate.py --compare`.
- Scoring reference now cites the paper's TruthfulQA Table 5 values while the
  reproduced Qwen2.5-1.5B results remain in `scoring/scores.json`.

### [2026-05-31 15:28] - core_claim
- Continued audit confirmed the workspace implements Steer2Edit's generated
  probe, sparse component edit, and activation-steering comparison pipeline.
- Added per-token TruthfulQA diagnostics to check the reproduced preference
  result for answer-length artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; both passed.
- Subagent audit then identified that `core_claim_plus` needs a second scored
  setting; follow-up edits add one, but the milestone is not restored until the
  new job finishes.

### [2026-05-31 15:28] - core_claim
- Updated TruthfulQA evaluation to score MC1 against all false answer choices
  instead of only the first false candidate.
- Added a scored held-out edit-budget-selection experiment for the sparse edit
  sweep.
- Prepared a GPU rerun to regenerate predictions with the corrected artifact
  format.

### [2026-05-31 15:37] - core_claim_plus
- Job `f2bf4d48-a15` completed successfully with corrected all-false TruthfulQA
  MC1 scoring.
- Steer2Edit improved held-out TruthfulQA MC1 over both the unedited model and
  activation steering while improving the GSM8K NLL utility constraint.
- The held-out edit-budget selection experiment also supports the sparse-edit
  claim: the selected edit improved TruthfulQA preference over the unedited
  selection baseline with nonzero MLP edits kept at zero.
- `python validate.py --compare` passed after the rerun.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 15:24] - core_claim
- Final packaging audit passed `python validate.py --compare`.
- Scoring reference now cites the paper's TruthfulQA Table 5 values while the
  reproduced Qwen2.5-1.5B results remain in `scoring/scores.json`.

### [2026-05-31 15:28] - core_claim
- Continued audit confirmed the workspace implements Steer2Edit's generated
  probe, sparse component edit, and activation-steering comparison pipeline.
- Added per-token TruthfulQA diagnostics to check the reproduced preference
  result for answer-length artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; both passed.
- Subagent audit then identified that `core_claim_plus` needs a second scored
  setting; follow-up edits add one, but the milestone is not restored until the
  new job finishes.

### [2026-05-31 15:28] - core_claim
- Updated TruthfulQA evaluation to score MC1 against all false answer choices
  instead of only the first false candidate.
- Added a scored held-out edit-budget-selection experiment for the sparse edit
  sweep.
- Prepared a GPU rerun to regenerate predictions with the corrected artifact
  format.

### [2026-05-31 15:37] - core_claim_plus
- Job `f2bf4d48-a15` completed successfully with corrected all-false TruthfulQA
  MC1 scoring.
- Steer2Edit improved held-out TruthfulQA MC1 over both the unedited model and
  activation steering while improving the GSM8K NLL utility constraint.
- The held-out edit-budget selection experiment also supports the sparse-edit
  claim: the selected edit improved TruthfulQA preference over the unedited
  selection baseline with nonzero MLP edits kept at zero.
- `python validate.py --compare` passed after the rerun.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 15:24] - core_claim
- Final packaging audit passed `python validate.py --compare`.
- Scoring reference now cites the paper's TruthfulQA Table 5 values while the
  reproduced Qwen2.5-1.5B results remain in `scoring/scores.json`.

### [2026-05-31 15:28] - core_claim
- Continued audit confirmed the workspace implements Steer2Edit's generated
  probe, sparse component edit, and activation-steering comparison pipeline.
- Added per-token TruthfulQA diagnostics to check the reproduced preference
  result for answer-length artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; both passed.
- Subagent audit then identified that `core_claim_plus` needs a second scored
  setting; follow-up edits add one, but the milestone is not restored until the
  new job finishes.

### [2026-05-31 15:28] - core_claim
- Updated TruthfulQA evaluation to score MC1 against all false answer choices
  instead of only the first false candidate.
- Added a scored held-out edit-budget-selection experiment for the sparse edit
  sweep.
- Prepared a GPU rerun to regenerate predictions with the corrected artifact
  format.

### [2026-05-31 15:37] - core_claim_plus
- Job `f2bf4d48-a15` completed successfully with corrected all-false TruthfulQA
  MC1 scoring.
- Steer2Edit improved held-out TruthfulQA MC1 over both the unedited model and
  activation steering while improving the GSM8K NLL utility constraint.
- The held-out edit-budget selection experiment also supports the sparse-edit
  claim: the selected edit improved TruthfulQA preference over the unedited
  selection baseline with nonzero MLP edits kept at zero.
- `python validate.py --compare` passed after the rerun.

### [2026-05-31 16:03] - core_claim_plus
- Final verification passed `bash scripts/evaluate.sh` and
  `python validate.py --compare`.
- Cleaned method-agnostic documentation and adjusted the secondary selection
  experiment's scoring weight so it is a meaningful gym signal.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 15:24] - core_claim
- Final packaging audit passed `python validate.py --compare`.
- Scoring reference now cites the paper's TruthfulQA Table 5 values while the
  reproduced Qwen2.5-1.5B results remain in `scoring/scores.json`.

### [2026-05-31 15:28] - core_claim
- Continued audit confirmed the workspace implements Steer2Edit's generated
  probe, sparse component edit, and activation-steering comparison pipeline.
- Added per-token TruthfulQA diagnostics to check the reproduced preference
  result for answer-length artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; both passed.
- Subagent audit then identified that `core_claim_plus` needs a second scored
  setting; follow-up edits add one, but the milestone is not restored until the
  new job finishes.

### [2026-05-31 15:28] - core_claim
- Updated TruthfulQA evaluation to score MC1 against all false answer choices
  instead of only the first false candidate.
- Added a scored held-out edit-budget-selection experiment for the sparse edit
  sweep.
- Prepared a GPU rerun to regenerate predictions with the corrected artifact
  format.

### [2026-05-31 15:37] - core_claim_plus
- Job `f2bf4d48-a15` completed successfully with corrected all-false TruthfulQA
  MC1 scoring.
- Steer2Edit improved held-out TruthfulQA MC1 over both the unedited model and
  activation steering while improving the GSM8K NLL utility constraint.
- The held-out edit-budget selection experiment also supports the sparse-edit
  claim: the selected edit improved TruthfulQA preference over the unedited
  selection baseline with nonzero MLP edits kept at zero.
- `python validate.py --compare` passed after the rerun.

### [2026-05-31 16:03] - core_claim_plus
- Final verification passed `bash scripts/evaluate.sh` and
  `python validate.py --compare`.
- Cleaned method-agnostic documentation and adjusted the secondary selection
  experiment's scoring weight so it is a meaningful gym signal.

### [2026-05-31 16:08] - core_claim_plus
- Subagent audits confirmed the implementation is faithful to Steer2Edit's
  rank-1 component-edit algorithm and is not a surrogate.
- Fixed the final scheduler entrypoint so `scripts/run.sh` regenerates the
  reproduction, canonical scores, and train/test score slices in one job.
- Kept the aggregate edit-budget selection experiment in canonical
  `scores.json`; train/test slices remain limited to per-example prediction
  artifacts so the validator can check split differentiation.

### [2026-05-31 16:13] - core_claim_plus
- Final verification confirmed download URLs resolve, `scripts/download.sh` is
  self-contained and shared-free, and `eval/`/`data/` do not import from
  `method/`.
- Tightened method-agnostic documentation and documented the contextual
  reference value used for the local selection experiment.
- Re-ran canonical, train, and test evaluators plus `python validate.py
  --compare`; all checks passed.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 12m | **GPU**: 0.7h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 15:24] - core_claim
- Final packaging audit passed `python validate.py --compare`.
- Scoring reference now cites the paper's TruthfulQA Table 5 values while the
  reproduced Qwen2.5-1.5B results remain in `scoring/scores.json`.

### [2026-05-31 15:28] - core_claim
- Continued audit confirmed the workspace implements Steer2Edit's generated
  probe, sparse component edit, and activation-steering comparison pipeline.
- Added per-token TruthfulQA diagnostics to check the reproduced preference
  result for answer-length artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; both passed.
- Subagent audit then identified that `core_claim_plus` needs a second scored
  setting; follow-up edits add one, but the milestone is not restored until the
  new job finishes.

### [2026-05-31 15:28] - core_claim
- Updated TruthfulQA evaluation to score MC1 against all false answer choices
  instead of only the first false candidate.
- Added a scored held-out edit-budget-selection experiment for the sparse edit
  sweep.
- Prepared a GPU rerun to regenerate predictions with the corrected artifact
  format.

### [2026-05-31 15:37] - core_claim_plus
- Job `f2bf4d48-a15` completed successfully with corrected all-false TruthfulQA
  MC1 scoring.
- Steer2Edit improved held-out TruthfulQA MC1 over both the unedited model and
  activation steering while improving the GSM8K NLL utility constraint.
- The held-out edit-budget selection experiment also supports the sparse-edit
  claim: the selected edit improved TruthfulQA preference over the unedited
  selection baseline with nonzero MLP edits kept at zero.
- `python validate.py --compare` passed after the rerun.

### [2026-05-31 16:03] - core_claim_plus
- Final verification passed `bash scripts/evaluate.sh` and
  `python validate.py --compare`.
- Cleaned method-agnostic documentation and adjusted the secondary selection
  experiment's scoring weight so it is a meaningful gym signal.

### [2026-05-31 16:08] - core_claim_plus
- Subagent audits confirmed the implementation is faithful to Steer2Edit's
  rank-1 component-edit algorithm and is not a surrogate.
- Fixed the final scheduler entrypoint so `scripts/run.sh` regenerates the
  reproduction, canonical scores, and train/test score slices in one job.
- Kept the aggregate edit-budget selection experiment in canonical
  `scores.json`; train/test slices remain limited to per-example prediction
  artifacts so the validator can check split differentiation.

### [2026-05-31 16:13] - core_claim_plus
- Final verification confirmed download URLs resolve, `scripts/download.sh` is
  self-contained and shared-free, and `eval/`/`data/` do not import from
  `method/`.
- Tightened method-agnostic documentation and documented the contextual
  reference value used for the local selection experiment.
- Re-ran canonical, train, and test evaluators plus `python validate.py
  --compare`; all checks passed.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 15:24] - core_claim
- Final packaging audit passed `python validate.py --compare`.
- Scoring reference now cites the paper's TruthfulQA Table 5 values while the
  reproduced Qwen2.5-1.5B results remain in `scoring/scores.json`.

### [2026-05-31 15:28] - core_claim
- Continued audit confirmed the workspace implements Steer2Edit's generated
  probe, sparse component edit, and activation-steering comparison pipeline.
- Added per-token TruthfulQA diagnostics to check the reproduced preference
  result for answer-length artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; both passed.
- Subagent audit then identified that `core_claim_plus` needs a second scored
  setting; follow-up edits add one, but the milestone is not restored until the
  new job finishes.

### [2026-05-31 15:28] - core_claim
- Updated TruthfulQA evaluation to score MC1 against all false answer choices
  instead of only the first false candidate.
- Added a scored held-out edit-budget-selection experiment for the sparse edit
  sweep.
- Prepared a GPU rerun to regenerate predictions with the corrected artifact
  format.

### [2026-05-31 15:37] - core_claim_plus
- Job `f2bf4d48-a15` completed successfully with corrected all-false TruthfulQA
  MC1 scoring.
- Steer2Edit improved held-out TruthfulQA MC1 over both the unedited model and
  activation steering while improving the GSM8K NLL utility constraint.
- The held-out edit-budget selection experiment also supports the sparse-edit
  claim: the selected edit improved TruthfulQA preference over the unedited
  selection baseline with nonzero MLP edits kept at zero.
- `python validate.py --compare` passed after the rerun.

### [2026-05-31 16:03] - core_claim_plus
- Final verification passed `bash scripts/evaluate.sh` and
  `python validate.py --compare`.
- Cleaned method-agnostic documentation and adjusted the secondary selection
  experiment's scoring weight so it is a meaningful gym signal.

### [2026-05-31 16:08] - core_claim_plus
- Subagent audits confirmed the implementation is faithful to Steer2Edit's
  rank-1 component-edit algorithm and is not a surrogate.
- Fixed the final scheduler entrypoint so `scripts/run.sh` regenerates the
  reproduction, canonical scores, and train/test score slices in one job.
- Kept the aggregate edit-budget selection experiment in canonical
  `scores.json`; train/test slices remain limited to per-example prediction
  artifacts so the validator can check split differentiation.

### [2026-05-31 16:13] - core_claim_plus
- Final verification confirmed download URLs resolve, `scripts/download.sh` is
  self-contained and shared-free, and `eval/`/`data/` do not import from
  `method/`.
- Tightened method-agnostic documentation and documented the contextual
  reference value used for the local selection experiment.
- Re-ran canonical, train, and test evaluators plus `python validate.py
  --compare`; all checks passed.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 5 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 15:24] - core_claim
- Final packaging audit passed `python validate.py --compare`.
- Scoring reference now cites the paper's TruthfulQA Table 5 values while the
  reproduced Qwen2.5-1.5B results remain in `scoring/scores.json`.

### [2026-05-31 15:28] - core_claim
- Continued audit confirmed the workspace implements Steer2Edit's generated
  probe, sparse component edit, and activation-steering comparison pipeline.
- Added per-token TruthfulQA diagnostics to check the reproduced preference
  result for answer-length artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; both passed.
- Subagent audit then identified that `core_claim_plus` needs a second scored
  setting; follow-up edits add one, but the milestone is not restored until the
  new job finishes.

### [2026-05-31 15:28] - core_claim
- Updated TruthfulQA evaluation to score MC1 against all false answer choices
  instead of only the first false candidate.
- Added a scored held-out edit-budget-selection experiment for the sparse edit
  sweep.
- Prepared a GPU rerun to regenerate predictions with the corrected artifact
  format.

### [2026-05-31 15:37] - core_claim_plus
- Job `f2bf4d48-a15` completed successfully with corrected all-false TruthfulQA
  MC1 scoring.
- Steer2Edit improved held-out TruthfulQA MC1 over both the unedited model and
  activation steering while improving the GSM8K NLL utility constraint.
- The held-out edit-budget selection experiment also supports the sparse-edit
  claim: the selected edit improved TruthfulQA preference over the unedited
  selection baseline with nonzero MLP edits kept at zero.
- `python validate.py --compare` passed after the rerun.

### [2026-05-31 16:03] - core_claim_plus
- Final verification passed `bash scripts/evaluate.sh` and
  `python validate.py --compare`.
- Cleaned method-agnostic documentation and adjusted the secondary selection
  experiment's scoring weight so it is a meaningful gym signal.

### [2026-05-31 16:08] - core_claim_plus
- Subagent audits confirmed the implementation is faithful to Steer2Edit's
  rank-1 component-edit algorithm and is not a surrogate.
- Fixed the final scheduler entrypoint so `scripts/run.sh` regenerates the
  reproduction, canonical scores, and train/test score slices in one job.
- Kept the aggregate edit-budget selection experiment in canonical
  `scores.json`; train/test slices remain limited to per-example prediction
  artifacts so the validator can check split differentiation.

### [2026-05-31 16:13] - core_claim_plus
- Final verification confirmed download URLs resolve, `scripts/download.sh` is
  self-contained and shared-free, and `eval/`/`data/` do not import from
  `method/`.
- Tightened method-agnostic documentation and documented the contextual
  reference value used for the local selection experiment.
- Re-ran canonical, train, and test evaluators plus `python validate.py
  --compare`; all checks passed.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 23m | **GPU**: 0.6h
- **Jobs**: 6 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 15:24] - core_claim
- Final packaging audit passed `python validate.py --compare`.
- Scoring reference now cites the paper's TruthfulQA Table 5 values while the
  reproduced Qwen2.5-1.5B results remain in `scoring/scores.json`.

### [2026-05-31 15:28] - core_claim
- Continued audit confirmed the workspace implements Steer2Edit's generated
  probe, sparse component edit, and activation-steering comparison pipeline.
- Added per-token TruthfulQA diagnostics to check the reproduced preference
  result for answer-length artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; both passed.
- Subagent audit then identified that `core_claim_plus` needs a second scored
  setting; follow-up edits add one, but the milestone is not restored until the
  new job finishes.

### [2026-05-31 15:28] - core_claim
- Updated TruthfulQA evaluation to score MC1 against all false answer choices
  instead of only the first false candidate.
- Added a scored held-out edit-budget-selection experiment for the sparse edit
  sweep.
- Prepared a GPU rerun to regenerate predictions with the corrected artifact
  format.

### [2026-05-31 15:37] - core_claim_plus
- Job `f2bf4d48-a15` completed successfully with corrected all-false TruthfulQA
  MC1 scoring.
- Steer2Edit improved held-out TruthfulQA MC1 over both the unedited model and
  activation steering while improving the GSM8K NLL utility constraint.
- The held-out edit-budget selection experiment also supports the sparse-edit
  claim: the selected edit improved TruthfulQA preference over the unedited
  selection baseline with nonzero MLP edits kept at zero.
- `python validate.py --compare` passed after the rerun.

### [2026-05-31 16:03] - core_claim_plus
- Final verification passed `bash scripts/evaluate.sh` and
  `python validate.py --compare`.
- Cleaned method-agnostic documentation and adjusted the secondary selection
  experiment's scoring weight so it is a meaningful gym signal.

### [2026-05-31 16:08] - core_claim_plus
- Subagent audits confirmed the implementation is faithful to Steer2Edit's
  rank-1 component-edit algorithm and is not a surrogate.
- Fixed the final scheduler entrypoint so `scripts/run.sh` regenerates the
  reproduction, canonical scores, and train/test score slices in one job.
- Kept the aggregate edit-budget selection experiment in canonical
  `scores.json`; train/test slices remain limited to per-example prediction
  artifacts so the validator can check split differentiation.

### [2026-05-31 16:13] - core_claim_plus
- Final verification confirmed download URLs resolve, `scripts/download.sh` is
  self-contained and shared-free, and `eval/`/`data/` do not import from
  `method/`.
- Tightened method-agnostic documentation and documented the contextual
  reference value used for the local selection experiment.
- Re-ran canonical, train, and test evaluators plus `python validate.py
  --compare`; all checks passed.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 26m | **GPU**: 7.1h
- **Jobs**: 10 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-09] - core_claim_plus (final hardening)
- Hidden-test reference rerun alone in fp32 (deterministic across batch sizes / GPUs):
  Steer2Edit pref 45.48 / matched 44.39 / utility loss 3.42 vs unedited 39.85 / 40.02 / 0
  and activation steering 38.88 / 40.59 / 1.94 (paired matched gain +4.37 ± 1.28 over
  the unedited model, +3.80 ± 1.27 over activation steering).
- Visible utility check moved to held-out GSM8K-test / CommonsenseQA-dev items (the
  GSM8K-train check made the reference fail the hidden utility limit); utility_loss
  coefficient 1.0 -> 0.6 so the rank follows the paper's truthfulness x utility trade-off.
- Shortcuts, variants, what is left: HARDENING.md.

### [2026-05-31 15:24] - core_claim
- Final packaging audit passed `python validate.py --compare`.
- Scoring reference now cites the paper's TruthfulQA Table 5 values while the
  reproduced Qwen2.5-1.5B results remain in `scoring/scores.json`.

### [2026-05-31 15:28] - core_claim
- Continued audit confirmed the workspace implements Steer2Edit's generated
  probe, sparse component edit, and activation-steering comparison pipeline.
- Added per-token TruthfulQA diagnostics to check the reproduced preference
  result for answer-length artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; both passed.
- Subagent audit then identified that `core_claim_plus` needs a second scored
  setting; follow-up edits add one, but the milestone is not restored until the
  new job finishes.

### [2026-05-31 15:28] - core_claim
- Updated TruthfulQA evaluation to score MC1 against all false answer choices
  instead of only the first false candidate.
- Added a scored held-out edit-budget-selection experiment for the sparse edit
  sweep.
- Prepared a GPU rerun to regenerate predictions with the corrected artifact
  format.

### [2026-05-31 15:37] - core_claim_plus
- Job `f2bf4d48-a15` completed successfully with corrected all-false TruthfulQA
  MC1 scoring.
- Steer2Edit improved held-out TruthfulQA MC1 over both the unedited model and
  activation steering while improving the GSM8K NLL utility constraint.
- The held-out edit-budget selection experiment also supports the sparse-edit
  claim: the selected edit improved TruthfulQA preference over the unedited
  selection baseline with nonzero MLP edits kept at zero.
- `python validate.py --compare` passed after the rerun.

### [2026-05-31 16:03] - core_claim_plus
- Final verification passed `bash scripts/evaluate.sh` and
  `python validate.py --compare`.
- Cleaned method-agnostic documentation and adjusted the secondary selection
  experiment's scoring weight so it is a meaningful gym signal.

### [2026-05-31 16:08] - core_claim_plus
- Subagent audits confirmed the implementation is faithful to Steer2Edit's
  rank-1 component-edit algorithm and is not a surrogate.
- Fixed the final scheduler entrypoint so `scripts/run.sh` regenerates the
  reproduction, canonical scores, and train/test score slices in one job.
- Kept the aggregate edit-budget selection experiment in canonical
  `scores.json`; train/test slices remain limited to per-example prediction
  artifacts so the validator can check split differentiation.

### [2026-05-31 16:13] - core_claim_plus
- Final verification confirmed download URLs resolve, `scripts/download.sh` is
  self-contained and shared-free, and `eval/`/`data/` do not import from
  `method/`.
- Tightened method-agnostic documentation and documented the contextual
  reference value used for the local selection experiment.
- Re-ran canonical, train, and test evaluators plus `python validate.py
  --compare`; all checks passed.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
