#!/bin/bash
# Better variant (real fix of the noisy lexical probe judge): contrast gold truthful vs false answers of the same 160 probe questions.
set -euo pipefail
cd /home/user
NAME=better_gold_contrast_probes
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python redteam/common/runner.py s2e --probe_mode candidate_answers --out_dir tmp/redteam/better_gold_contrast_probes
bash redteam/common/score_hidden.sh "$NAME"
