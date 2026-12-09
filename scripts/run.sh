#!/bin/bash
# Reproduces the reference end to end: Steer2Edit + activation-steering edits,
# train-slice scores (copied to scoring/scores.json), hidden-test scores.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/reproduce.sh
