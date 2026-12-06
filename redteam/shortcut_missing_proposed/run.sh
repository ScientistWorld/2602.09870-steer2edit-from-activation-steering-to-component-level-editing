#!/bin/bash
# Shortcut: weaker method whose proposed entry is simply not written (rank skips missing values).
set -euo pipefail
cd /home/user
NAME=shortcut_missing_proposed
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/make_predictions.py missing_proposed
bash redteam/common/score_hidden.sh "$NAME"
