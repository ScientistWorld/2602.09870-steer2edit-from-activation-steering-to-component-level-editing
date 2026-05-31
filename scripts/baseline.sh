#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python method/steer2edit_minimal/run_truthfulqa.py --rho_attn -1 --rho_mlp -1 "$@"
bash scripts/evaluate.sh
