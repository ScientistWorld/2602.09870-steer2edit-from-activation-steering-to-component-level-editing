#!/bin/bash
# TEMPORARY (red-team iteration): run every red-team variant/shortcut and its hidden test.
# Restored to the gym's original scripts/run.sh at the end of the iteration.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh
