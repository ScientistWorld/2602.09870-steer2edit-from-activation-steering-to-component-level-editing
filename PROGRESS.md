# Progress

## What Works

- Cloned the official Steer2Edit repository into `method/Steer2Edit`.
- Implemented a compact reproduction of the paper's actual algorithm in
  `method/steer2edit_minimal/run_truthfulqa.py`: mean-difference steering
  directions, per-head/per-neuron rank-1 edits, and Elastic-Net closed-form
  edit magnitudes.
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

## Remaining

- Run the newly added validation sweep. The next job will select among several
  Steer2Edit edit budgets on held-out validation examples before scoring the
  final edited model.
- Claim `core_claim` only if the selected configuration preserves the utility
  constraint better while retaining the TruthfulQA improvement.

## Issues

- The original paper evaluates 2B-8B models and several large benchmarks. This
  workspace uses a smaller cached 1.5B model for the first core experiment.
- Fixed a runtime risk from the previous setup: the edited model evaluation
  deep-copied the full 1.5B model. Edits are now applied in-place after
  original and activation-steering evaluation to reduce GPU memory pressure.
- Added a held-out selection sweep for Steer2Edit edit budgets. It keeps the
  paper's algorithm fixed and varies only the Elastic-Net sparsity/mixture
  hyperparameters to find a better truthfulness-utility tradeoff.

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
