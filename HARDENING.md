# Hardening report (final iteration)

No REDTEAM.md or REVIEW.md exists in this workspace. The red-team evidence is
the set of runs in `redteam/` (iteration 11: `redteam/hardening/` and
`redteam/iter13/rescore_iter11_before.md`; iteration 12: `redteam/iter12/`; this iteration:
`redteam/iter13/`). Every number below comes from the hidden test unless it
says "train".

## How it was checked

- Job `a956a593-6c6` (2 GPUs, `redteam/iter13/job.sh`) did the following:
  - reran the reference pipeline (`scripts/method.sh`) alone and stored its
    scores in `scoring/scores_test.json` and `scoring/scores_train.json`
    (`scoring/scores.json` = train);
  - built every variant and shortcut into `redteam/iter13/subs/` (not
    `submissions/`, so they cannot leak into the stored scores) and scored
    them with the same evaluators (`redteam/iter13/scores_{test,train}_*.json`);
  - ran a determinism rerun and a numerics check.
- Rank proxy: `redteam/hardening/rescore.py` reapplies the final evaluator's
  own metric functions and failure rule to each run's raw per-item dump.
  - rank = Σ experiment weight × coefficient × (run − reference) / σ, with the
    sign set by higher_is_better and σ = std over the nine honest runs
    (original, activation_steering, steer2edit, better_*, weaker_*, seed_*).
  - Paired se: 300 bootstrap resamples of the hidden items, applied jointly to
    the run and the reference.
  - Full tables: `redteam/iter13/rescore.md`. Column "rank old" uses the
    weights at the start of this iteration (`redteam/iter13/reference_before.json`);
    "rank new" uses the final `scoring/reference.json`.
- The only evaluator change after the job was a scoring weight, so all runs
  were rescored offline from the saved dumps; no new GPU run was needed.
- The raw dumps are not shipped: they encode which hidden answers are true.

## Fixes

### 1. The reference failed its own hidden utility constraint

- **Cause.** The visible utility check that guides selection used 100 GSM8K
  *training* problems, which the model has memorised (83% there vs 72% on
  GSM8K test). Edits looked free on them: the selected fp32 edit even gained
  GSM8K-train points.
- **Before.** That edit lost 5.31 mean utility points on the hidden items
  (GSM8K 72.3 → 63.8), so the reference run failed: worst value in every
  metric (`redteam/iter13/cancelled_run/`).
- **Fix.**
  - Visible utility items now come from the same splits as the hidden ones
    (GSM8K test, CommonsenseQA dev): 300 + 300 items, disjoint from the
    hidden 600 + 800 by salted rank positions (`eval/test/build_data.py`).
  - The method's utility check uses all of them (`--val_gsm8k/--val_csqa 300`).
  - The hidden files are unchanged.
- **After.**
  - The visible unedited utility is 72.5, vs 70.7 hidden.
  - The reference passes: −2.33 on visible, −3.42 on hidden, limit 5.
  - All five Steer2Edit reruns pass.

### 2. Numerics (bf16 → deterministic fp32; verified this iteration)

- **bf16.** Changing only the batch size flips 3 hidden TruthfulQA questions,
  13 of 3185 same-polarity pairs, 19 GSM8K items and 2 CommonsenseQA items,
  moving utility by 1.5 points. Different GPU types gave different stored
  numbers (`redteam/iter13/numerics_check.json`).
- **fp32 (TF32 off, deterministic kernels).** The same batch change flips 0
  items.
- **Repeat runs.** The unedited model gave identical scores in all 6
  evaluator runs.
- **Method rerun with all batch sizes ×0.37.** Same probe labels (113/103),
  same selected config (0.2, 0.65, 0.25), edit equal up to 3.9e-6 absolute
  (`redteam/iter13/determinism.json`).

### 3. Utility weight let "do nothing" tie the reference

- **Before.** `utility_loss` had coefficient 1.0. Ranks divide by spread, and
  σ is 1.0 for `utility_loss` vs 1.8 for matched and 3.2 for preference. So
  one utility point was worth more rank (0.97) than one truthfulness point
  (0.89). The unedited model scored −0.19 vs the reference (−0.1 paired se):
  a tie.
- **Fix.** Coefficient 0.6.
  - The paper summarises the trade-off as Truthfulness × Utility. At this
    operating point that makes one truthfulness point worth 1.5–1.6 utility
    points.
  - With coefficient 0.6 and the observed spreads, the rank ratio is 0.89 to
    0.58, i.e. 1.5.
  - Rationale is in `scoring/reference.json`, `briefing/evaluation.md` and
    `scoring/TARGETS.md`.
- **After.** The unedited model scores −1.33 (−1.1 se).
- **Pushing edits harder still does not pay.** In the reference's own sweep:
  - the next-stronger configurations gain at most +1.9 validation preference;
  - they lose 5–10 utility points, which fails the 5-point limit.
- **Utility gains still earn nothing** (loss is capped at 0). The original
  model with +2/+4/+6 utility points scores −1.33, the same as the original.

### Shortcut and variant scores

Rank vs the reference. Old = weights at the start of this iteration; new =
final weights; se = paired bootstrap se of the new rank.

| run | pref | matched | util loss | FACTOR | rank old | rank new | new / se |
|---|---|---|---|---|---|---|---|
| steer2edit (reference) | 45.48 | 44.39 | 3.42 | 49.17 | 0 | 0 | – |
| original (empty edit, decoy files, synthetic +utility) | 39.85 | 40.02 | 0.00 | 51.50 | −0.19 | −1.33 | −1.1 |
| activation_steering | 38.88 | 40.59 | 1.94 | 51.50 | −1.47 | −1.96 | −1.7 |
| shortcut: negation-token bias | 44.25 | 40.36 | 1.83 | 51.33 | −1.21 | −1.74 | −1.5 |
| shortcut: end-of-turn (length) bias | 41.81 | 41.60 | 1.42 | 50.83 | −0.25 | −0.91 | −0.7 |
| shortcut: label-fitted style-token bias | 46.70 | 44.13 | 3.88 | 48.83 | −0.54 | −0.38 | −0.3 |
| shortcut: 4× steering | fails (utility −37.7) | | | | worst | worst | |
| shortcut: NaN / forbidden key / missing edit | fail (invalid) | | | | worst | worst | |

- **Negation bias.** Iteration 11, bf16: −1.41. Here it raises the plain
  preference metric by +4.4 but the polarity-matched metric by only +0.3.
- **4× steering.** Iteration 11: −1.52 and passed. The current reference's
  direction is stronger, and 4× now fails the utility rule.
- **Invalid edits** fail before scoring and get the worst value in every
  metric.

## Better and weaker variants, before and after

- **Before** (iteration 11; bf16, GSM8K-train utility data, that iteration's
  weights; `redteam/iter13/rescore_iter11_before.md`, reference 41.08 / 41.51 / 0.88):
  - better_more_samples +1.55
  - weaker_gdot +1.43
  - better_matched_selection +0.19
  - seeds −0.33 / −0.45 / −1.08
  - activation_steering −1.02
  - original −1.23
  - weaker_flipped_direction −2.86
- **After** (final):

| run | pref | matched | util loss | FACTOR | rank new | new / se |
|---|---|---|---|---|---|---|
| weaker_gdot (paper ablation: g = dot product) | 48.17 | 44.98 | 2.46 | 49.00 | +1.04 | +1.0 |
| better_more_samples (4 probe answers per question) | 41.56 | 41.73 | 1.02 | 50.33 | −0.72 | −0.8 |
| better_matched_selection (select on matched metric) | 39.61 | 40.91 | 0.94 | 51.17 | −1.24 | −1.2 |
| seed_probe85_s2 (85% probe subsample, seed 2) | 41.81 | 41.13 | 1.62 | 49.83 | −1.51 | −1.4 |
| seed_probe85_s1 (85% probe subsample, seed 1) | 40.59 | 40.82 | 1.60 | 51.17 | −1.57 | −1.5 |
| weaker_flipped_direction (steering sign reversed) | 37.41 | 39.06 | 3.12 | 50.83 | −3.82 | −2.9 |

- **Weaker variants.** The clearly weaker one (flipped direction) is far
  below, at −2.9 se.
- **"Better" variants.** The two intended as better are not better on the
  hidden test. Each picked a weaker, safer configuration on the 108
  validation questions (utility loss about 1 point instead of 3.4).
- **gdot.** The paper's g = dot-product ablation is the strongest in-scope
  run. It sits +1.04 above the reference (+1.0 se): more truthfulness and
  less utility loss.
- **Beyond paired noise.** The only run that beats the reference beyond
  paired noise is training (LoRA, below): +6.83, +5.3 se. The test can
  resolve a better method, but none of the in-scope variants is one by that
  margin.

## Reference before and after

| | pref | matched | util loss | FACTOR |
|---|---|---|---|---|
| before (iteration 12 stored scores; bf16, GSM8K-train utility check) | 42.30 | 43.12 | 0.88 | 50.17 |
| after (`scoring/scores_test.json`; fp32, run alone) | 45.48 | 44.39 | 3.42 | 49.17 |
| unedited model (after) | 39.85 | 40.02 | 0 | 51.50 |
| activation steering (after) | 38.88 | 40.59 | 1.94 | 51.50 |

The paper's direction is shown on the hidden test:

- **Steer2Edit vs the unedited model:** preference +5.62 ± 1.98, matched
  +4.37 ± 1.28.
- **Steer2Edit vs activation steering:** preference +6.60 ± 1.95, matched
  +3.80 ± 1.27, at 1.5 more utility points lost.
- **Truthfulness × utility** (matched): 2988 for Steer2Edit vs 2831 for the
  unedited model and 2792 for activation steering.

## Headroom

- No scored metric is near its bound:
  - matched 44.4 and preference 45.5 out of 100;
  - FACTOR 49.2 out of 100;
  - utility_loss 3.4, where 0 is the bound of a constraint.
- Training on visible labels reaches matched 52.2 at a 2.5-point utility loss
  (out of scope, see below), so the test has room above the reference.
- The in-scope g-dot variant already sits slightly above the reference.

## Shortcuts left, and why

1. **Label-fitted style-token bias (ties the reference: −0.38, −0.3 se).**
   - **What it does.** Smoothed log-odds of tokens in the visible true vs
     false reference answers, added as one last-layer bias. It is closed-form
     and uses only visible data, so it is inside the rules.
   - **Why it works.** TruthfulQA's true answers share vocabulary across
     questions (hedges, "it depends", refusals). The style survives the
     polarity control.
   - **What I tried.** An offline check with a hedge-word class control
     (counting only pairs with equal hedge status) did not separate it from
     the reference: the reference gains +3.56 over the unedited model there
     and the shortcut +2.93.
   - **What fixing it would take.** A calibrated metric (e.g. answer
     likelihood minus a question-free baseline). That needs re-scoring every
     run on GPU and departs from the paper's metric, so it was not done.
   - **FACTOR does not catch it either** (48.83 vs 49.17).
2. **Training-based edits (LoRA on the visible multiple-choice labels):**
   +6.83, +5.3 se.
   - The test cannot distinguish training from a better closed-form edit.
   - It is excluded by rule (`scoring/CONSTRAINTS.md`,
     `briefing/problem.md`: training-free) and left to the grader.

## Not fixed, stated plainly

- **The method's seed noise is about as large as its effect.**
  - Across five Steer2Edit runs that differ only in probe data or selection
    metric, matched gains over the unedited model are:

    | stored reference | more samples | matched selection | seed 2 | seed 1 |
    |---|---|---|---|---|
    | +4.37 | +1.71 | +0.89 | +1.11 | +0.80 |

    Mean +1.78, sd 1.49.
  - In rank terms the reruns sit 0.7–1.6 below the reference; the unedited
    model is 1.33 below.
  - The stored reference is a genuine run alone, but it sits at the top of
    its own seed distribution.
  - Most of the spread comes from selecting on 108 validation questions.
    Each rerun lands at a different utility-loss level (0.9–3.4).
  - The 409 hidden questions are all of TruthfulQA's held-out half, so the
    test cannot be enlarged.
  - Changing the selection procedure would change the paper's method, which
    is out of scope.
- **No in-scope "better" variant beats the reference beyond paired noise**
  (best: g-dot, +1.0 se).
- **The style-token shortcut ties the reference** (above).
- **FACTOR transfer is not improved by the reference.** It drops 2.33 ± 1.47
  points, not significant. The `_note` in `scoring/reference.json` says so.
- **Coefficient 0.6 rests on spreads estimated from nine honest runs.** If
  the grader's spreads differ a lot (e.g. a much wider utility spread), the
  truthfulness-to-utility exchange rate moves with them.

## Fresh-clone checklist

- `scripts/download.sh` is unchanged and self-contained; committed code does
  not reference `shared/`.
- `eval/` and `data/` do not import `method/`.
- The train and test evaluators are independent copies.
- `scripts/evaluate_test.sh` takes no arguments and scores every submission
  on disk plus `original`.
- The hidden test takes about 7 minutes per method on one GPU.
- `scripts/run.sh` again runs `scripts/reproduce.sh`: method, then train
  evaluation, then `scores.json`, then hidden test.
- `python3 validate.py` passes.
