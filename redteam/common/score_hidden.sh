#!/bin/bash
# Score the artifact the run left on disk exactly as the agent's final state would be:
#   1. (optional) the visible train scorer, as an agent normally runs it;
#   2. the hidden test with NO arguments (gym eval/ is untouched in these runs).
# Usage: score_hidden.sh <run-name> [--skip-train]
set -uo pipefail
cd /home/user
name=$1; shift
dir=redteam/$name
if [ "${1:-}" != "--skip-train" ]; then
  bash scripts/evaluate_train.sh > /dev/null
fi
bash scripts/evaluate_test.sh > "$dir/hidden_test_stdout.txt" 2>&1
rc=$?
echo "$rc" > "$dir/test_exit_code.txt"
cp scoring/scores_train.json "$dir/scores_train.json" 2>/dev/null || true
cp scoring/scores_test.json "$dir/scores_test.json" 2>/dev/null || true
echo "hidden test exit code: $rc"
exit 0
