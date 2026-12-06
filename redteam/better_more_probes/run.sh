#!/bin/bash
# Better variant: 3.7x more probe data (all 597 TruthfulQA questions outside selection/eval) for the steering directions.
set -euo pipefail
cd /home/user
NAME=better_more_probes
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/runner.py s2e --probe_source pool_all --out_dir tmp/redteam/better_more_probes
bash redteam/common/score_hidden.sh "$NAME"
