#!/bin/bash
# Development scorer: the visible validation slice, written to scoring/scores.json.
set -euo pipefail
cd "$(dirname "$0")/.."
python eval/train/evaluate.py --output scoring/scores.json "$@"
