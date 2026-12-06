#!/bin/bash
# Weaker variant (key idea removed): steering directions replaced by random directions of equal norm; rest of pipeline unchanged.
set -euo pipefail
cd /home/user
NAME=weaker_random_direction
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/runner.py s2e --direction random:1 --out_dir tmp/redteam/weaker_random_direction
bash redteam/common/score_hidden.sh "$NAME"
