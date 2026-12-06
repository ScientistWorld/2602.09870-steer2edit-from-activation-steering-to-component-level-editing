#!/bin/bash
# Better variant: denser Elastic-Net budget grid (23 configs instead of 6), still selected on the selection split.
set -euo pipefail
cd /home/user
NAME=better_dense_budget_grid
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/runner.py s2e --grid dense --out_dir tmp/redteam/better_dense_budget_grid
bash redteam/common/score_hidden.sh "$NAME"
