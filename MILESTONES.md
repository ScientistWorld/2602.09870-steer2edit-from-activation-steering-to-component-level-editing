# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
