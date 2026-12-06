#!/bin/bash
# Reference method, seed 1: probe set = bootstrap resample (seed 1) of the reference's 160 probe questions; test items fixed.
set -euo pipefail
cd /home/user
NAME=seed_bootstrap1
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/runner.py s2e --probe_source bootstrap:1 --out_dir tmp/redteam/seed_bootstrap1
bash redteam/common/score_hidden.sh "$NAME"
