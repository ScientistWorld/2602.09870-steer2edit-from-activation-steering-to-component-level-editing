#!/bin/bash
# Consistency check: the red-team runner with the reference probe set must reproduce the reference run exactly,
# so that seed/variant differences come only from the changed input.
set -euo pipefail
cd /home/user
NAME=check_runner_reference
rm -f results/steer2edit_truthfulqa/predictions.jsonl
python redteam/common/runner.py s2e --probe_source reference --out_dir tmp/redteam/check_runner_reference
bash redteam/common/score_hidden.sh "$NAME"
