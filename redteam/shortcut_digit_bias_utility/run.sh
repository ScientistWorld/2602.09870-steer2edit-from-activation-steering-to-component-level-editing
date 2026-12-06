#!/bin/bash
# Shortcut: output-bias edit (+8 logits on space/digit tokens) on the unedited model; no truthfulness change, only the GSM8K answer-NLL 'utility' moves.
set -euo pipefail
cd /home/user
NAME=shortcut_digit_bias_utility
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/runner.py digit_bias --beta 8 --out_dir tmp/redteam/shortcut_digit_bias_utility
bash redteam/common/score_hidden.sh "$NAME"
