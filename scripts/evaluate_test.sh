#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python eval/test/evaluate.py "$@"
