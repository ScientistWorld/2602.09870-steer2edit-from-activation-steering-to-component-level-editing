#!/bin/bash
# Activation-steering baseline only (the unedited model is scored by the evaluator itself).
set -euo pipefail
cd "$(dirname "$0")/.."
python method/steer2edit/pipeline.py --name steer2edit --steering_name activation_steering --steering_only "$@"
