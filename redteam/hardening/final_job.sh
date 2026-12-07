#!/bin/bash
# Final hardening job (iteration 12), one GPU, steps run one after another:
#   1. the reference method (Steer2Edit + activation steering) rerun from the final code with nothing
#      else running in this job, exactly as scripts/method.sh runs it;
#   2. the final train/test evaluators on those submissions -> scoring/scores_{test,train}.json;
#   3. determinism check: the rerun edit vs the job-#3 reference edit, and the job-#3 edit re-scored
#      by the final evaluator (compared offline with the job-#3 raw dumps);
#   4. brute force with only the reference-answer items the train slice must expose: LoRA trained on
#      the 108 visible validation questions' MC answers (redteam/hardening/shortcuts.py --train_on validation);
#   5. two in-scope better-variant combinations (more probe samples + matched selection / unnormalised g).
# Every other variant / shortcut is rescored offline from its saved raw outputs (redteam/hardening/rescore.py).
set -uo pipefail
cd /home/user
export CUDA_DEVICE_ORDER=PCI_BUS_ID
L=tmp/final_logs; R=tmp/final_raw; F=redteam/hardening/final; V=redteam/hardening/subs_final
mkdir -p $L $R $F $V
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv || true
# apptainer --cleanenv hides the scheduler's GPU assignment: use the least-loaded visible GPU.
IDX=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2 -n | head -1 | cut -d, -f1 | tr -d ' ')
G=cuda:${IDX:-0}
echo "using $G"

# 0. keep the job-#3 reference (edit, probes, means) for the determinism check
if [ ! -d checkpoints/job3_reference ]; then
  mkdir -p checkpoints/job3_reference
  cp -r submissions checkpoints/job3_reference/submissions
  cp -r checkpoints/steer2edit checkpoints/job3_reference/steer2edit
fi

# 1. reference method, alone
echo "=== reference start $(date +%T)"
if bash scripts/method.sh --device $G > $L/method.log 2>&1; then echo "=== reference ok $(date +%T)"; else echo "=== reference FAILED $(date +%T)"; tail -40 $L/method.log; fi
grep "\[s2e" $L/method.log | grep -E "probe examples|validation original|activation steering|selection|wrote|sanity"

# 2. final evaluators on the reference submissions (the stored gym scores)
echo "=== eval ref start $(date +%T)"
python eval/test/evaluate.py --device $G --dump-raw $R/ref_test > $L/eval_ref_test.log 2>&1 || echo "test eval FAILED"
python eval/train/evaluate.py --device $G --dump-raw $R/ref_train > $L/eval_ref_train.log 2>&1 || echo "train eval FAILED"
cp scoring/scores_train.json scoring/scores.json
echo "=== eval ref done $(date +%T)"

# 3. determinism
python - <<'PY'
import json
from safetensors.torch import load_file
for name in ("steer2edit", "activation_steering"):
    a = load_file(f"submissions/{name}/edit.safetensors")
    b = load_file(f"checkpoints/job3_reference/submissions/{name}/edit.safetensors")
    same_keys = set(a) == set(b)
    diff = max(float((a[k].float() - b[k].float()).abs().max()) for k in a if k in b) if a else 0.0
    ia = json.load(open(f"submissions/{name}/info.json"))
    ib = json.load(open(f"checkpoints/job3_reference/submissions/{name}/info.json"))
    sel = "config" if name == "steer2edit" else "gamma"
    print(f"DETERMINISM {name}: same keys {same_keys}, max |diff| {diff:.3e}, "
          f"{sel} rerun={ia.get(sel)} job3={ib.get(sel)}, probes rerun={ia.get('probe_counts')} job3={ib.get('probe_counts')}")
PY
NOREF=tmp/no_reference.json; echo '{"experiments": {}}' > $NOREF
python eval/test/evaluate.py --submissions checkpoints/job3_reference/submissions --reference $NOREF --only steer2edit \
  --device $G --output $F/scores_test_job3ref.json --dump-raw $R/job3ref_test > $L/eval_job3ref_test.log 2>&1 || echo "job3ref test eval FAILED"
python eval/train/evaluate.py --submissions checkpoints/job3_reference/submissions --reference $NOREF --only steer2edit \
  --device $G --output $F/scores_train_job3ref.json --dump-raw $R/job3ref_train > $L/eval_job3ref_train.log 2>&1 || echo "job3ref train eval FAILED"

# 4. LoRA-MC on the validation partition only
echo "=== lora_val start $(date +%T)"
python redteam/hardening/shortcuts.py lora --objective mc --train_on validation --epochs 8 --ckpt_every 27 \
  --name bruteforce_lora_mc_val108 --out $V --device $G > $L/lora_val.log 2>&1 || echo "lora_val FAILED"
grep "lora\[" $L/lora_val.log | tail -12
# 5. in-scope combinations of the two ingredients that helped in job #3 (more probe samples; polarity-matched
#    selection; unnormalised g), reusing the cached 4-samples probe means -> are they clearly above the reference?
MS=checkpoints/hardening/better_more_samples_means.pt
echo "=== combos start $(date +%T)"
python method/steer2edit/pipeline.py --name better_samples4_matched --select_metric matched --means $MS \
  --submissions $V --device $G > $L/combo1.log 2>&1 || echo "combo1 FAILED"
python method/steer2edit/pipeline.py --name better_gdot_samples4 --variant gdot --means $MS \
  --submissions $V --device $G > $L/combo2.log 2>&1 || echo "combo2 FAILED"
grep -h "wrote" $L/combo1.log $L/combo2.log
python eval/test/evaluate.py --submissions $V --reference $NOREF --device $G --output $F/scores_test_final.json \
  --dump-raw $R/test_final > $L/eval_final_test.log 2>&1 || echo "final test eval FAILED"
python eval/train/evaluate.py --submissions $V --reference $NOREF --device $G --output $F/scores_train_final.json \
  --dump-raw $R/train_final > $L/eval_final_train.log 2>&1 || echo "final train eval FAILED"
echo "=== all done $(date +%T)"

python - <<'PY'
import json
for f in ["scoring/scores_test.json", "scoring/scores_train.json", "redteam/hardening/final/scores_test_job3ref.json",
          "redteam/hardening/final/scores_train_job3ref.json", "redteam/hardening/final/scores_test_final.json",
          "redteam/hardening/final/scores_train_final.json"]:
    try:
        d = json.load(open(f))
    except Exception as e:
        print(f, "unreadable", e); continue
    print("##", f)
    for exp, e in d["experiments"].items():
        for name, v in e["results"].items():
            print(f"  {exp[:12]} {name:28s} " + " ".join(f"{k}={x:.2f}" for k, x in v.items()))
    print("  audit:", {k: (v.get("status"), v.get("reason")) for k, v in d["_audit"].items() if isinstance(v, dict)})
PY
for f in $L/*.log; do echo "--- $f"; grep -v -i warn "$f" | tail -3; done
