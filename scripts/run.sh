#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/reproduce.sh \
  --probe_mode generated \
  --probe_samples 160 \
  --probe_max_new_tokens 48 \
  --sweep \
  --selection_samples 60 \
  --eval_samples 160 \
  --gsm8k_samples 80 \
  --selection_gsm8k_samples 30
