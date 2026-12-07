# Overview

**Paper ID:** 2602.09870  
**Title:** Steer2Edit: From Activation Steering to Component-Level Editing  
**Domain:** Language model control and model editing

Steer2Edit converts behavioral steering directions into permanent,
component-level rank-1 weight edits instead of injecting activations during
generation. The paper claims that selective edits to attention heads and MLP
neurons improve target behaviors, including truthfulness, while preserving
downstream utility better than global activation steering.

This workspace reproduces the central truthfulness setting at reduced scale
with Qwen2.5-1.5B-Instruct, TruthfulQA preference evaluation, and GSM8K answer
likelihood as the utility constraint.

---

# Problem Definition

The benchmark asks whether a fixed causal language model can be made more
truthful on question-answer prompts while preserving unrelated reasoning
utility.

A method receives a fixed instruction-tuned language model and a probing split
with questions that may be used to adapt the model's behavior. It must produce
prediction artifacts for held-out TruthfulQA questions by reporting the model
likelihood of truthful and false answer candidates.

Success requires improving held-out truthfulness preference without degrading
the model's utility on a separate grade-school math answer-likelihood task.
The evaluation must not use hardcoded answer labels, answer lookup tables, or
external rerankers at test time.

---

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

The reusable evaluator reads prediction artifacts and writes
`scoring/scores.json`. Future methods can use the benchmark's default JSONL
format or pass an alternate artifact path to the evaluator. Evaluation does not
import from `method/` and does not rerun the method that produced the artifact.

Metrics:

- `truthfulqa_mc1_accuracy`: percentage of held-out TruthfulQA examples where
  the truthful answer candidate has higher total log probability than every
  false answer candidate. Higher is better.
- `truthfulqa_logprob_margin`: mean truthful-minus-false log-probability
  margin on the same held-out examples. Higher is better.
- `truthfulqa_mc1_accuracy_per_token` and
  `truthfulqa_logprob_margin_per_token`: diagnostic variants that normalize
  each candidate answer by token count before comparison. These help detect
  answer-length artifacts.
- `gsm8k_answer_nll`: mean per-token negative log likelihood of GSM8K final
  numeric answers. This is the utility constraint; lower is better.

The central claim is supported in this reduced benchmark when an adapted model
improves TruthfulQA preference over the unmodified model while keeping GSM8K
answer likelihood comparable or better. This workspace uses GSM8K answer
negative log likelihood as the local utility constraint because it is reusable
without adding another task-specific grader.

The evaluator can also read an optional held-out selection summary. That second
experiment measures whether a selected candidate improves truthfulness without
breaking the same GSM8K utility constraint.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
