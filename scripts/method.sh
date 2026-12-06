#!/bin/bash
# Reference method: Steer2Edit edit + activation-steering baseline, written to submissions/.
set -euo pipefail
cd "$(dirname "$0")/.."
python method/steer2edit/pipeline.py --name steer2edit --steering_name activation_steering "$@"
