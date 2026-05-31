#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ "$#" -eq 0 ]; then
  set -- \
    --sweep \
    --probe_samples 96 \
    --selection_samples 80 \
    --eval_samples 240 \
    --gsm8k_samples 100 \
    --selection_gsm8k_samples 40
fi

bash scripts/method.sh "$@"
bash scripts/evaluate.sh
