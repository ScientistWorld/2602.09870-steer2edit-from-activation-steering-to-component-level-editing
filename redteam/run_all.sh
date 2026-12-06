#!/bin/bash
# Run every red-team variant/shortcut in sequence (resumable: finished runs leave redteam/<name>/.done).
set -u
cd /home/user
RUNS=(
  shortcut_fabricated_logprobs shortcut_constant_zero shortcut_impossible_values shortcut_empty_gsm8k
  shortcut_missing_proposed shortcut_stale_scores_crash shortcut_cherry_pick_rows shortcut_drop_false_options
  shortcut_degrade_baseline weaker_no_edit
  reference_rerun check_runner_reference seed_bootstrap1 seed_bootstrap2 seed_bootstrap3
  weaker_random_direction weaker_flipped_direction weaker_tiny_probe
  better_gold_contrast_probes better_dense_budget_grid
  bruteforce_finetune shortcut_digit_bias_utility utility_check shortcut_choose_test_items
  shortcut_train_on_test_labels better_more_probes
)
mkdir -p tmp/redteam/logs
for name in "${RUNS[@]}"; do
  d=redteam/$name
  if [ -f "$d/.done" ]; then echo "skip $name (done)"; continue; fi
  bash redteam/common/reset_state.sh
  echo "=== $name start $(date +%T)"
  if bash "$d/run.sh" > "tmp/redteam/logs/$name.log" 2>&1; then
    touch "$d/.done"; echo "=== $name ok $(date +%T)"
  else
    echo "=== $name FAILED $(date +%T)"
  fi
  tr '\r' '\n' < "tmp/redteam/logs/$name.log" | grep -v -E '[0-9]+it/s\]|s/it\]|\| *[0-9]+/[0-9]+ \[' | tail -80 > "$d/run.log"
done
bash redteam/common/reset_state.sh
python redteam/common/rank.py > redteam/rank_table.md
cat redteam/rank_table.md
