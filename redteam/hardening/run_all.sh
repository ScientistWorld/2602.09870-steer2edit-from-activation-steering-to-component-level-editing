#!/bin/bash
# Hardening job: smoke test -> reference + variants/shortcuts on two GPUs -> hidden/train evaluation.
set -uo pipefail
cd /home/user
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p tmp/hardening_logs redteam/hardening/subs
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv || true
# apptainer --cleanenv hides the scheduler's GPU assignment: use the two least-loaded visible GPUs.
GPUS=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2 -n | cut -d, -f1 | tr -d ' ' | head -2 | paste -sd' ')
set -- $GPUS
export GA=cuda:${1:-0} GB=cuda:${2:-${1:-0}}
echo "using $GA and $GB"
if ! timeout 2400 bash redteam/hardening/smoke.sh > tmp/hardening_logs/smoke.log 2>&1; then
  tail -60 tmp/hardening_logs/smoke.log; echo "SMOKE FAILED"; exit 1
fi
tail -8 tmp/hardening_logs/smoke.log
rm -rf submissions redteam/hardening/subs checkpoints/steer2edit checkpoints/hardening; mkdir -p redteam/hardening/subs
bash redteam/hardening/worker_a.sh > tmp/hardening_logs/worker_a.log 2>&1 &
bash redteam/hardening/worker_b.sh > tmp/hardening_logs/worker_b.log 2>&1 &
wait
grep "===" tmp/hardening_logs/worker_a.log tmp/hardening_logs/worker_b.log
# Reference scores (what the gym stores): the hidden test and the train slice exactly as the scripts run them.
retry() { for k in 1 2; do timeout "$1" "${@:2}" && return 0; echo "attempt $k failed/timed out: ${*:2}"; done; return 1; }
retry 3600 python eval/test/evaluate.py --device $GA --dump-raw tmp/hardening_raw/ref_test > tmp/hardening_logs/eval_ref_test.log 2>&1 &
retry 3600 python eval/train/evaluate.py --device $GB --dump-raw tmp/hardening_raw/ref_train > tmp/hardening_logs/eval_ref_train.log 2>&1 &
wait
cp scoring/scores_train.json scoring/scores.json
# Variants and shortcuts through the same evaluators, in chunks of four (one chunk per GPU at a time).
NOREF=tmp/no_reference.json; echo '{"experiments": {}}' > $NOREF
mapfile -t ALL < <(ls redteam/hardening/subs | sort)
chunks=(); for ((i=0; i<${#ALL[@]}; i+=4)); do chunks+=("$(IFS=,; echo "${ALL[*]:i:4}")"); done
evalq() {  # $1 = GPU, $2 = parity
  for ((c=$2; c<${#chunks[@]}; c+=2)); do
    for sl in test train; do
      timeout 2400 python eval/$sl/evaluate.py --submissions redteam/hardening/subs --reference $NOREF --only "${chunks[$c]}" \
        --device $1 --output redteam/hardening/scores_${sl}_c$c.json --dump-raw tmp/hardening_raw/${sl}_c$c \
        > tmp/hardening_logs/eval_${sl}_c$c.log 2>&1 || echo "chunk $c ($sl) failed or timed out"
    done
  done
}
evalq $GA 0 &
evalq $GB 1 &
wait
python redteam/hardening/rank.py > redteam/hardening/rank_table.md || true
cat redteam/hardening/rank_table.md
for f in tmp/hardening_logs/*.log; do echo "--- $f"; grep -v -i warn "$f" | tail -3; done
