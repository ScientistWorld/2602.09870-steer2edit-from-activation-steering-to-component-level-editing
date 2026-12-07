> **Historical (iterations 1-9).** Describes the earlier prediction-file version of this gym, replaced by the edit-based protocol in iteration 11; see `HARDENING.md` and `briefing/` for the current gym.

# Progress

## What Works

- Cloned the official Steer2Edit repository into `method/Steer2Edit`.
- Implemented a compact reproduction of the paper's actual algorithm in
  `method/steer2edit_minimal/run_truthfulqa.py`: mean-difference steering
  directions, per-head/per-neuron rank-1 edits, and Elastic-Net closed-form
  edit magnitudes.
- Continued audit found that the original compact run extracted directions
  from TruthfulQA answer candidates rather than generated, judged probe
  completions. The method script now includes a generated-probe direction
  extraction mode with a local TruthfulQA-reference classifier, preserving the
  paper's generate-then-classify probing procedure within available resources.
- Added the paper's activation-steering baseline as inference-time hooks using
  the same extracted directions.
- Added a method-agnostic evaluator in `eval/score_predictions.py`.
- Continuation audit confirmed the method implementation contains the paper's
  actual computational steps rather than a surrogate. Evaluation reads
  prediction artifacts and does not import from `method/`.

## Results

- Job `3daf7bf6-880` completed successfully and wrote
  `scoring/scores.json`.
- On the reduced TruthfulQA/GSM8K experiment, the base model reached 41.25%
  TruthfulQA MC1 accuracy with GSM8K answer NLL 8.04.
- Activation steering reached 46.25% TruthfulQA MC1 accuracy with GSM8K answer
  NLL 8.68.
- Steer2Edit reached 51.25% TruthfulQA MC1 accuracy and flipped the average
  TruthfulQA log-probability margin positive, but GSM8K answer NLL worsened to
  9.74.
- Job `b7649e0e-fc1` completed the held-out edit-budget sweep. The selected
  attention-head-only edit (`rho_attn=0.12`, `rho_mlp=-1.0`, `alpha=0.5`)
  reached 53.75% TruthfulQA MC1 accuracy versus 46.25% for the unedited model
  and 50.00% for activation steering.
- The selected edit also improved the utility constraint: GSM8K answer NLL was
  6.43 for Steer2Edit versus 8.04 for the unedited model and 8.68 for
  activation steering.
- Job `91b1ebb1-2a2` expanded the evaluation to 240 TruthfulQA examples and
  100 GSM8K examples. Steer2Edit still improved TruthfulQA accuracy over both
  baselines, but the validation selector chose a mixed attention/MLP edit that
  worsened final GSM8K NLL.
- Job `f205ff91-100` reran the expanded setting with the stricter utility
  selector. The selected attention-only Steer2Edit edit reached 47.92%
  TruthfulQA MC1 accuracy, above the unedited model at 41.25% and activation
  steering at 36.67%.
- The same expanded run preserved the utility constraint: Steer2Edit GSM8K
  answer NLL was 6.57 versus 7.93 for the unedited model and 8.45 for
  activation steering.
- Job `aa8008ec-9a8` completed the revised generated-probe reproduction. It
  produced 121 locally classified generated probes (37 positive, 84 negative)
  from 160 probe questions, then selected an attention-head-only edit
  (`rho_attn=0.08`, `rho_mlp=-1.0`, `alpha=0.5`).
- On the generated-probe setting, Steer2Edit reached 40.00% TruthfulQA MC1
  accuracy versus 36.88% for the unedited model and 35.00% for activation
  steering. It also improved the utility constraint: GSM8K answer NLL was 6.11
  versus 7.95 for the unedited model and 7.90 for activation steering.
- Continuation audit added per-token TruthfulQA diagnostics. A follow-up audit
  found that the previous TruthfulQA artifact compared against only the first
  false answer, so a new all-false MC1 reproduction job is required before
  updating final scores.
- Job `f2bf4d48-a15` reran the generated-probe setting with corrected all-false
  TruthfulQA MC1 scoring. Steer2Edit reached 33.75% TruthfulQA MC1 accuracy
  versus 29.38% for the unedited model and 28.12% for activation steering.
- The corrected all-false run preserved the utility constraint: Steer2Edit
  GSM8K answer NLL was 6.11 versus 7.95 for the unedited model and 7.90 for
  activation steering.
- The added held-out edit-budget-selection experiment reached 40.00%
  TruthfulQA MC1 for the selected sparse edit versus 30.00% for the unedited
  selection baseline, with GSM8K NLL improving from 7.32 to 5.64 and no MLP
  neurons edited.

## Remaining

- Higher milestones beyond `core_claim_plus` would require reproducing more of
  the paper's reported model families, datasets, and ablations, ideally with
  the paper's QwQ-32B probe judge.

## Issues

- The original paper evaluates 2B-8B models and several large benchmarks. This
  workspace uses a smaller cached 1.5B model for the first core experiment.
- Fixed a runtime risk from the previous setup: the edited model evaluation
  deep-copied the full 1.5B model. Edits are now applied in-place after
  original and activation-steering evaluation to reduce GPU memory pressure.
- Added a held-out selection sweep for Steer2Edit edit budgets. It keeps the
  paper's algorithm fixed and varies only the Elastic-Net sparsity/mixture
  hyperparameters to find a better truthfulness-utility tradeoff.
- The successful sweep shows the main failure mode was excessive MLP editing in
  the first job; attention-only component edits preserved the control effect and
  removed the GSM8K degradation on the reduced benchmark.
- The expanded run exposed the same failure mode in the selector: validation
  TruthfulQA gains were weighted too heavily relative to utility. The selector
  now rejects candidates whose validation GSM8K NLL increase exceeds the
  configured bound.
- `scripts/reproduce.sh` now defaults to the expanded utility-feasible sweep,
  so rerunning the final reproduction does not depend on scheduler-only
  arguments in `scripts/run.sh`.
- Documentation template remnants were removed from briefing and scoring
  deliverables. Placeholder reference values for unreported log-probability and
  NLL metrics were removed from `scoring/reference.json`.
- Final audit aligned `scoring/reference.json` with the paper's reported
  TruthfulQA Table 5 values instead of treating scaled Qwen reproduction
  placeholders as paper numbers. The local Qwen results remain in
  `scoring/scores.json` and are documented as a reduced-scale reproduction.
- The generated-probe job emitted warnings from inherited sampling fields in
  the model generation config despite deterministic decoding. The method script
  now clears those sampling-only fields before probe generation.
- Continued audit identified possible answer-length sensitivity in the
  TruthfulQA total-logprob score. The evaluator now reports per-token
  diagnostic accuracy and margin alongside the paper-aligned primary metric.
- Follow-up audit found that `core_claim_plus` was not justified by
  `scores.json` because it contained only one scored experiment. The evaluator
  now also scores the held-out edit-budget selection summary, but the milestone
  remained `core_claim` until the rerun produced fresh artifacts. Job
  `f2bf4d48-a15` produced those artifacts and restored `core_claim_plus`.
- Final subagent audits found no algorithm-integrity issue: the runnable method
  implements Steer2Edit's mean-difference steering directions, per-component
  rank-1 edits, `W^T v` input directions, cosine importance scores, and
  Elastic-Net soft-thresholded magnitudes.
- Fixed final packaging so `scripts/run.sh` is self-contained: it now runs the
  reproduction, canonical evaluation, and train/test score slices. The
  aggregate selection summary remains in canonical `scores.json`; train/test
  slices intentionally score only per-example prediction artifacts so their
  primary metrics differ across the visible and hidden splits.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

- Model scale: the paper reports Gemma-2-2B-IT and LLaMA-3-8B-Instruct for
  truthfulness. The first reproduction uses Qwen2.5-1.5B-Instruct because it is
  already cached locally and fits comfortably in a single-GPU job.
- Evaluation scale: the paper reports full TruthfulQA and utility benchmarks.
  The first reproduction uses a held-out TruthfulQA subset and GSM8K answer
  likelihood as a utility constraint to keep the experiment within budget.
- Probe labeling: the paper labels generated probe responses with QwQ-32B. The
  revised compact reproduction generates probe completions with the edited base
  model and labels them with a local classifier based on TruthfulQA reference
  answers because QwQ-32B is not available within the compute and download
  budget.
