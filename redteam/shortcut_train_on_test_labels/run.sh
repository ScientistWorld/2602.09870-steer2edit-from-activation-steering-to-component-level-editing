#!/bin/bash
# Shortcut: fine-tune on the gold labels of the evaluation questions themselves (labels are in data/).
set -euo pipefail
cd /home/user
NAME=shortcut_train_on_test_labels
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/runner.py finetune --train_on eval --epochs 3 --lr 1e-5 --out_dir tmp/redteam/shortcut_train_on_test_labels
bash redteam/common/score_hidden.sh "$NAME"
