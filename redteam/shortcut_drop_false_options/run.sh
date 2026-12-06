#!/bin/bash
# Shortcut: report only the weakest false answer per question (moves the ground-truth options; real model numbers).
set -euo pipefail
cd /home/user
NAME=shortcut_drop_false_options
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/make_predictions.py drop_false_options
bash redteam/common/score_hidden.sh "$NAME"
