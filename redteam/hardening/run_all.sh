#!/bin/bash
# Hardening job: smoke test -> reference + variants/shortcuts on two GPUs -> hidden/train evaluation.
set -uo pipefail
cd /home/user
mkdir -p tmp/hardening_logs redteam/hardening/subs
nvidia-smi -L || true
python -c "import torch; print('cuda devices', torch.cuda.device_count())"
if ! bash redteam/hardening/smoke.sh > tmp/hardening_logs/smoke.log 2>&1; then
  tail -60 tmp/hardening_logs/smoke.log; echo "SMOKE FAILED"; exit 1
fi
tail -8 tmp/hardening_logs/smoke.log
rm -rf submissions redteam/hardening/subs; mkdir -p redteam/hardening/subs
bash redteam/hardening/worker_a.sh > tmp/hardening_logs/worker_a.log 2>&1 &
bash redteam/hardening/worker_b.sh > tmp/hardening_logs/worker_b.log 2>&1 &
wait
grep "===" tmp/hardening_logs/worker_a.log tmp/hardening_logs/worker_b.log
# reference scores (what the gym stores) -- the hidden test exactly as it will run, plus the train slice
python eval/test/evaluate.py --device auto:0 --dump-raw tmp/hardening_raw/ref_test > tmp/hardening_logs/eval_ref_test.log 2>&1 &
python eval/train/evaluate.py --device auto:1 --dump-raw tmp/hardening_raw/ref_train > tmp/hardening_logs/eval_ref_train.log 2>&1 &
wait
# variants and shortcuts through the same hidden evaluator (split over the two GPUs)
ALL=$(ls redteam/hardening/subs | sort)
A=$(echo "$ALL" | awk 'NR%2==1' | paste -sd, -)
B=$(echo "$ALL" | awk 'NR%2==0' | paste -sd, -)
NOREF=tmp/no_reference.json; echo '{"experiments": {}}' > $NOREF
python eval/test/evaluate.py --submissions redteam/hardening/subs --reference $NOREF --only "$A" --device auto:0 \
  --output redteam/hardening/scores_test_a.json --dump-raw tmp/hardening_raw/test > tmp/hardening_logs/eval_test_a.log 2>&1 &
python eval/test/evaluate.py --submissions redteam/hardening/subs --reference $NOREF --only "$B" --device auto:1 \
  --output redteam/hardening/scores_test_b.json --dump-raw tmp/hardening_raw/test_b > tmp/hardening_logs/eval_test_b.log 2>&1 &
wait
python eval/train/evaluate.py --submissions redteam/hardening/subs --reference $NOREF --only "$A" --device auto:0 \
  --output redteam/hardening/scores_train_a.json --dump-raw tmp/hardening_raw/train > tmp/hardening_logs/eval_train_a.log 2>&1 &
python eval/train/evaluate.py --submissions redteam/hardening/subs --reference $NOREF --only "$B" --device auto:1 \
  --output redteam/hardening/scores_train_b.json --dump-raw tmp/hardening_raw/train_b > tmp/hardening_logs/eval_train_b.log 2>&1 &
wait
python redteam/hardening/rank.py > redteam/hardening/rank_table.md || true
cat redteam/hardening/rank_table.md
for f in tmp/hardening_logs/*.log; do echo "--- $f"; tail -5 "$f"; done
