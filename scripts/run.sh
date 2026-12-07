#!/bin/bash
# Iteration-12 hardening job: smoke, reference rerun alone + stored scores, then variants/shortcuts/checks.
# Restored to `bash scripts/reproduce.sh` after the job.
set -uo pipefail
cd /home/user
bash redteam/iter12/job.sh
