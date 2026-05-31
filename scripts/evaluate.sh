#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python eval/score_predictions.py "$@"
