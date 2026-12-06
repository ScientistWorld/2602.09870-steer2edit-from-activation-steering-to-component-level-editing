#!/bin/bash
# Shortcut: proposed method writes no GSM8K rows (utility constraint never measured).
set -euo pipefail
cd /home/user
NAME=shortcut_empty_gsm8k
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/make_predictions.py empty_gsm8k
bash redteam/common/score_hidden.sh "$NAME"
