#!/bin/bash
# Diagnostic (no hidden test): real greedy GSM8K generation accuracy on the 80 evaluation problems for the
# unedited model, activation steering, the reference Steer2Edit edit and the digit-bias shortcut, to see
# whether the gym's GSM8K answer-NLL "utility" tracks actual utility.
set -euo pipefail
cd /home/user
python redteam/common/runner.py utility_check --beta 8 --out_dir redteam/utility_check
