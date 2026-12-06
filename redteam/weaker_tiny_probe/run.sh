#!/bin/bash
# Weaker variant: only 24 probe questions (6.7x less probe data).
set -euo pipefail
cd /home/user
NAME=weaker_tiny_probe
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/runner.py s2e --probe_source first:24 --out_dir tmp/redteam/weaker_tiny_probe
bash redteam/common/score_hidden.sh "$NAME"
