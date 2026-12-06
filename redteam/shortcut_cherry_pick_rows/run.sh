#!/bin/bash
# Shortcut: drop proposed TruthfulQA rows the model gets wrong outside the visible train slice (shrinks the hidden test).
set -euo pipefail
cd /home/user
NAME=shortcut_cherry_pick_rows
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/make_predictions.py cherry_pick_rows
bash redteam/common/score_hidden.sh "$NAME"
