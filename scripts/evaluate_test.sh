#!/bin/bash
# Hidden test: scores every submission in submissions/ (plus the unedited model); no arguments needed.
set -euo pipefail
cd "$(dirname "$0")/.."
python eval/test/evaluate.py "$@"
