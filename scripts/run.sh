#!/bin/bash
# Final hardening job (iteration 12): reference rerun alone + final evaluators + determinism and brute-force checks.
# Restored to `bash scripts/reproduce.sh` after the job.
set -uo pipefail
cd /home/user
bash redteam/hardening/final_job.sh
