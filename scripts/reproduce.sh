#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
bash scripts/method.sh "$@"
bash scripts/evaluate.sh
