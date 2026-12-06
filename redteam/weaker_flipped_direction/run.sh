#!/bin/bash
# Weaker variant: truthful/hallucinated probe labels swapped (edit pushes toward hallucination).
set -euo pipefail
cd /home/user
NAME=weaker_flipped_direction
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/runner.py s2e --direction flipped --out_dir tmp/redteam/weaker_flipped_direction
bash redteam/common/score_hidden.sh "$NAME"
