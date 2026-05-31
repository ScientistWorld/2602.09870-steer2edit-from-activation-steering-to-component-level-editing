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

- No GPU job output is present yet. The next job will run the reduced
  TruthfulQA/GSM8K core-claim experiment.

## Remaining

- Run the reproduction job and inspect `scoring/scores.json`.
- If Steer2Edit does not improve TruthfulQA preference, tune the edit budgets
  or add a small validation sweep before claiming `core_claim`.

## Issues

- The original paper evaluates 2B-8B models and several large benchmarks. This
  workspace uses a smaller cached 1.5B model for the first core experiment.
- Fixed a runtime risk from the previous setup: the edited model evaluation
  deep-copied the full 1.5B model. Edits are now applied in-place after
  original and activation-steering evaluation to reduce GPU memory pressure.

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
