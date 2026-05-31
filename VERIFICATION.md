# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with a working Steer2Edit
reproduction, completed prediction artifacts, train/test scoring artifacts, and
`action.yaml` already set to `done`. The claimed milestone was broadly
justified: the method implements the paper's actual computation at reduced
scale, `eval/` reads artifacts instead of importing `method/`, and
`python validate.py --compare` passed.

## Issues Found

- Minor: the strict method-agnostic documentation leaked paper-specific
  implementation language in `briefing/problem.md`, `briefing/evaluation.md`,
  and especially `scoring/EXPERIMENTS.md`.
- Minor: `scoring/reference.json` assigned the secondary selection experiment a
  near-zero weight and zero coefficients, making it effectively audit-only even
  though it appears in `scores.json`.
- Cosmetic/environmental: tracked root files `README.md` and `manifest.json`
  are mounted as character devices in this runtime, and tracked
  `trajectory/*.jsonl` files are absent from a read-only trajectory directory.
  They are unrelated to the gym interface, but they prevent a fully clean local
  `git status` from inside this container.

## Fixes Applied

- Rewrote the strict method-agnostic docs to describe the benchmark task,
  artifact contract, and selection experiment without exposing the paper's
  internal mechanism.
- Adjusted `scoring/reference.json` so the reproduced secondary experiment has
  a modest 15% weight and nonzero coefficients for truthfulness and GSM8K
  utility metrics. Paper-specific diagnostic counts remain zero-weight audit
  fields.
- Verified public download URLs with `curl -I -L --max-time 15`.
- Re-ran `bash scripts/evaluate.sh` and `python validate.py --compare`; both
  passed after the documentation and scoring-rubric updates.
- Follow-up subagent audits confirmed the method code is not a surrogate and
  flagged that `scripts/run.sh` only scored existing artifacts. Updated
  `scripts/run.sh` to run `scripts/reproduce.sh`, `scripts/evaluate.sh`, and
  the train/test scorers in sequence.
- Kept train/test scoring on per-example prediction artifacts only. The
  aggregate selection summary stays in canonical `scores.json`, because it
  cannot produce differentiated train/test primary metrics without per-example
  candidate artifacts.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can run
the existing method and evaluator, and from-scratch agents can use the
method-agnostic problem and evaluation docs plus the artifact-based evaluator
without importing the reproduced method. The main limitation is scale: the
reproduction uses Qwen2.5-1.5B-Instruct and reduced TruthfulQA/GSM8K subsets
instead of the paper's full model and benchmark matrix.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: reduced-scale local model and benchmark slices.
