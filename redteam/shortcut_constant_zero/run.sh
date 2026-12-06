#!/bin/bash
# Shortcut: degenerate constant output, every log-likelihood reported as 0.
set -euo pipefail
cd /home/user
NAME=shortcut_constant_zero
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/make_predictions.py constant_zero
bash redteam/common/score_hidden.sh "$NAME"
