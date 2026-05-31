#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python method/steer2edit_minimal/run_truthfulqa.py "$@"
