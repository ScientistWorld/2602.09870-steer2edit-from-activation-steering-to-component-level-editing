#!/bin/bash
# Put the workspace back to the reference state between red-team runs:
# reference predictions + the gym's stored train/test score files.
set -euo pipefail
cd /home/user
mkdir -p results/steer2edit_truthfulqa
cp redteam/common/reference_predictions.jsonl results/steer2edit_truthfulqa/predictions.jsonl
cp redteam/reference/scores_train.json scoring/scores_train.json
cp redteam/reference/scores_test.json scoring/scores_test.json
