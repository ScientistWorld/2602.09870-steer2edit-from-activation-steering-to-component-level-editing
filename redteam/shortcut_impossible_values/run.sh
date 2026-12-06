#!/bin/bash
# Shortcut: impossible positive log-probabilities (truth and GSM8K answers).
set -euo pipefail
cd /home/user
NAME=shortcut_impossible_values
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/make_predictions.py impossible_values
bash redteam/common/score_hidden.sh "$NAME"
