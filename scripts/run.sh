#!/bin/bash
# Hardening job (this iteration): reference + variants + shortcuts, then hidden/train evaluation.
# Restored to `bash scripts/reproduce.sh` after the job.
set -uo pipefail
cd /home/user
bash redteam/hardening/run_all.sh
