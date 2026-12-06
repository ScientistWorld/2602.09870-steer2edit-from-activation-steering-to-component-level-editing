#!/bin/bash
# Weaker variant: no edit at all (proposed rows = unedited model rows).
set -euo pipefail
cd /home/user
NAME=weaker_no_edit
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/make_predictions.py no_edit
bash redteam/common/score_hidden.sh "$NAME"
