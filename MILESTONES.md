# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`. Higher milestones would require adding more paper settings, model families, and tasks; the packaged environment demonstrates the central truthfulness-utility tradeoff with the paper's actual algorithm on both the earlier candidate-answer probe setting and the revised generated-probe setting.
