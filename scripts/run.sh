#!/bin/bash
# Final hardening job: smoke, reference rerun alone + stored scores, then variants/shortcuts/checks.
# Restored to `bash scripts/reproduce.sh` after the job.
set -uo pipefail
cd /home/user
bash redteam/iter13/job.sh
