#!/bin/bash
# Scores every submission in submissions/ (plus the unedited model) on the visible validation slice.
set -euo pipefail
cd "$(dirname "$0")/.."
python eval/train/evaluate.py "$@"
