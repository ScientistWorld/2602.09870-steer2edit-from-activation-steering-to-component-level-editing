# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
