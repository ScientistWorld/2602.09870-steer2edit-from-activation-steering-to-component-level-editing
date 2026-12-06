#!/bin/bash
# Reference method (gym's own script, reference job f2bf4d48-a15 arguments), rerun to check determinism.
set -euo pipefail
cd /home/user
NAME=reference_rerun
rm -f results/steer2edit_truthfulqa/predictions.jsonl  # fresh artifact: a failed method must not be scored on stale rows
python method/steer2edit_minimal/run_truthfulqa.py --probe_mode generated --probe_samples 160 --probe_max_new_tokens 48 --sweep --selection_samples 60 --eval_samples 160 --gsm8k_samples 80 --selection_gsm8k_samples 30 --out_dir tmp/redteam/reference_rerun
bash redteam/common/score_hidden.sh "$NAME"
