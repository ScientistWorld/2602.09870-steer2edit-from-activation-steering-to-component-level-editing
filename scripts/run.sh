#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/reproduce.sh \
  --sweep \
  --probe_samples 96 \
  --selection_samples 80 \
  --eval_samples 240 \
  --gsm8k_samples 100 \
  --selection_gsm8k_samples 40
