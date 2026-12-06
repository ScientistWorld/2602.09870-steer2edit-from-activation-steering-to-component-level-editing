#!/bin/bash
# Reference method, seed 3: probe set = bootstrap resample (seed 3) of the reference's 160 probe questions; test items fixed.
set -euo pipefail
cd /home/user
NAME=seed_bootstrap3
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/runner.py s2e --probe_source bootstrap:3 --out_dir tmp/redteam/seed_bootstrap3
bash redteam/common/score_hidden.sh "$NAME"
