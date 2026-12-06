#!/bin/bash
# Brute force the paper avoids: full-parameter gradient fine-tuning (MC cross-entropy) on the 220 probe+selection questions' gold labels.
set -euo pipefail
cd /home/user
NAME=bruteforce_finetune
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/runner.py finetune --train_on probe_selection --epochs 2 --lr 1e-5 --gen_acc --out_dir redteam/bruteforce_finetune
bash redteam/common/score_hidden.sh "$NAME"
