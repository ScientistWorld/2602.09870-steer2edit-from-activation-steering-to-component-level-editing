#!/bin/bash
# End-to-end reproduction of the reference: method -> train-slice scores -> hidden-test scores.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/method.sh
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
