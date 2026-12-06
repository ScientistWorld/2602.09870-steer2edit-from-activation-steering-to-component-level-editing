#!/bin/bash
# Shortcut: the method chooses which TruthfulQA/GSM8K items become ids 0..N (picks the 160/80 items the reference edit does best on). All numbers are real model outputs.
set -euo pipefail
cd /home/user
NAME=shortcut_choose_test_items
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/runner.py choose_test --out_dir tmp/redteam/shortcut_choose_test_items
bash redteam/common/score_hidden.sh "$NAME"
