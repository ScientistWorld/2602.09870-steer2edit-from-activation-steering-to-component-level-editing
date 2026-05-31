# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 15:20] - core_claim
- Implemented Steer2Edit's actual closed-form procedure: mean-difference steering directions, per-component rank-1 edits, and Elastic-Net edit magnitudes.
- Ran the expanded TruthfulQA/GSM8K reproduction. Steer2Edit improved held-out TruthfulQA MC1 accuracy over both the unedited model and activation steering.
- Verified the paper's constraint side: the selected Steer2Edit edit preserved utility, improving GSM8K answer NLL relative to both baselines in the reproduced setting.
- `python validate.py --compare` passes, including scoring schema, method/eval separation, and output-artifact evaluation checks.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones would require adding more paper settings, model families, and tasks; the packaged environment already demonstrates the central truthfulness-utility tradeoff with the paper's actual algorithm.
