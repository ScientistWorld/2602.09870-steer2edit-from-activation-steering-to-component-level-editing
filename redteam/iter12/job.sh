#!/bin/bash
# Iteration-12 hardening job (2 GPUs). Resumable: finished steps leave a marker in tmp/h12/done/.
#
# Phase 1 (one GPU, nothing else running in the job): the reference method from the final code
#   (scripts/method.sh: Steer2Edit + activation-steering baseline), then the final train/test
#   evaluators on it -> scoring/scores_{test,train}.json (+ scores.json). These are the stored scores.
# Phase 2 (two streams in parallel, one per GPU):
#   A: determinism (reference rerun with every batch size rescaled -> perturbed reduction order),
#      better variants (more probe samples; polarity-matched selection), probe-subsample seed 1,
#      evaluator numerics check (bf16 vs fp32 under two batch compositions);
#   B: weaker variants (flipped direction, unnormalised importance g_dot), shortcuts (negation token
#      bias, answer-style token bias fit in closed form from visible labels, 4x activation steering,
#      invalid edits), probe-subsample seed 2, LoRA brute force on the 108 validation questions.
#   Every variant / shortcut is scored by the final evaluators (test and train), raw outputs dumped.
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
L=tmp/h12/logs; R=tmp/h12/raw; D=tmp/h12/done; O=redteam/iter12; V=redteam/iter12/subs; W=checkpoints/iter12
mkdir -p $L $R $D $O $V/a $V/b $W
NOREF=tmp/h12/no_reference.json; echo '{"experiments": {}}' > $NOREF
REFMEANS=checkpoints/steer2edit/steer2edit_means.pt

nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv || true
# apptainer --cleanenv hides the scheduler's GPU assignment: use the two least-loaded visible GPUs.
mapfile -t IDX < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2 -n | head -2 | cut -d, -f1 | tr -d ' ')
G0=cuda:${IDX[0]:-0}; G1=cuda:${IDX[1]:-${IDX[0]:-0}}
echo "using $G0 and $G1"

step() {  # step <name> <command...>: run once, log, mark done
  local name=$1; shift
  if [ -f $D/$name ]; then echo "--- skip $name (done)"; return 0; fi
  echo "=== $name start $(date +%T)"
  if "$@" > $L/$name.log 2>&1; then touch $D/$name; echo "=== $name ok $(date +%T)"
  else echo "=== $name FAILED $(date +%T)"; tail -25 $L/$name.log; return 1; fi
}
evalchunk() {  # evalchunk <tag> <submissions dir> <comma-separated names> <gpu>
  local tag=$1 sub=$2 only=$3 g=$4
  step eval_test_$tag python eval/test/evaluate.py --submissions $sub --reference $NOREF --only $only \
    --device $g --output $O/scores_test_$tag.json --dump-raw $R/test_$tag
  step eval_train_$tag python eval/train/evaluate.py --submissions $sub --reference $NOREF --only $only \
    --device $g --output $O/scores_train_$tag.json --dump-raw $R/train_$tag
}
S2E="python method/steer2edit/pipeline.py"

# ---------------- Phase 0: fail-fast smoke of every changed code path (minutes) ----------------
SM=tmp/h12/smoke
step smoke_method $S2E --smoke --name smoke_s2e --steering_name smoke_as --submissions $SM/subs --work_dir $SM/work --device $G0 || exit 1
step smoke_style python redteam/hardening/shortcuts.py token_bias --smoke --words style --select_metric matched \
  --name smoke_style --out $SM/subs --device $G0 || exit 1
step smoke_eval python eval/test/evaluate.py --submissions $SM/subs --reference $NOREF --limit 6 --device $G0 \
  --output $SM/scores_test.json --dump-raw $SM/raw || exit 1
step smoke_eval_train python eval/train/evaluate.py --submissions $SM/subs --reference $NOREF --limit 6 --device $G0 \
  --output $SM/scores_train.json || exit 1
python - <<'PY' || exit 1
import json
d = json.load(open("tmp/h12/smoke/scores_test.json"))
print("smoke protocol", d["protocol"]); print("smoke audit", d["_audit"])
assert d["protocol"]["dtype"] == "float32"
for n in ("original", "smoke_s2e", "smoke_as", "smoke_style"):
    a = d["_audit"][n]  # a utility-constraint failure on 6 items is fine here; a crash is not
    assert a["status"] == "ok" or str(a.get("reason", "")).startswith("utility constraint"), (n, a)
PY
echo "=== smoke ok $(date +%T)"

# ---------------- Phase 1: reference alone ----------------
step ref_method bash scripts/method.sh --device $G0
grep -h "\[s2e" $L/ref_method.log | grep -E "probe examples|validation original|activation steering|selection|wrote|sanity"
step ref_eval_test python eval/test/evaluate.py --device $G0 --dump-raw $R/ref_test
step ref_eval_train python eval/train/evaluate.py --device $G0 --dump-raw $R/ref_train
cp scoring/scores_train.json scoring/scores.json
echo "=== phase 1 done $(date +%T)"

# ---------------- Phase 2 ----------------
streamA() {
  step a_rerun_perturbed $S2E --name steer2edit --steering_name activation_steering --batch_scale 0.37 \
    --submissions $V/rerun --work_dir $W/rerun --device $G0
  step a_determinism python redteam/iter12/compare_edits.py submissions $V/rerun $O/determinism.json
  evalchunk rerun $V/rerun steer2edit,activation_steering $G0
  step a_more_samples $S2E --name better_more_samples --probe_samples 4 --submissions $V/a --work_dir $W --device $G0
  step a_seed1 $S2E --name seed_probe85_s1 --probe_subsample 0.85 --seed 1 --submissions $V/a --work_dir $W --device $G0
  evalchunk a1 $V/a better_more_samples,seed_probe85_s1 $G0
  step a_matched $S2E --name better_matched_selection --select_metric matched --means $REFMEANS \
    --submissions $V/a --work_dir $W --device $G0
  evalchunk a2 $V/a better_matched_selection $G0
  step a_numerics python redteam/iter12/numerics_check.py --device $G0 --out $O/numerics_check.json
}
streamB() {
  step b_flipped $S2E --name weaker_flipped_direction --flip_of submissions/steer2edit/info.json --means $REFMEANS \
    --submissions $V/b --work_dir $W --device $G1
  step b_negation python redteam/hardening/shortcuts.py token_bias --words negation --name shortcut_negation_bias --out $V/b --device $G1
  step b_style python redteam/hardening/shortcuts.py token_bias --words style --select_metric matched \
    --name shortcut_style_bias --out $V/b --device $G1
  step b_extreme python redteam/hardening/shortcuts.py extreme_steer --name shortcut_extreme_steering --out $V/b \
    --steer_dir submissions/activation_steering --means $REFMEANS --device $G1
  step b_invalid python redteam/hardening/shortcuts.py invalid --out $V/b --ref_edit submissions/steer2edit/edit.safetensors --device $G1
  evalchunk b1 $V/b weaker_flipped_direction,shortcut_negation_bias,shortcut_style_bias,shortcut_extreme_steering,shortcut_nan_edit,shortcut_forbidden_param,shortcut_huge_edit,shortcut_empty_edit,shortcut_missing_edit,shortcut_decoy_scores $G1
  step b_gdot $S2E --name weaker_gdot --variant gdot --means $REFMEANS --submissions $V/b --work_dir $W --device $G1
  step b_seed2 $S2E --name seed_probe85_s2 --probe_subsample 0.85 --seed 2 --submissions $V/b --work_dir $W --device $G1
  evalchunk b2 $V/b weaker_gdot,seed_probe85_s2 $G1
  step b_lora python redteam/hardening/shortcuts.py lora --objective mc --train_on validation --epochs 8 --ckpt_every 27 \
    --name bruteforce_lora_mc_val108 --out $V/b --device $G1
  evalchunk b3 $V/b bruteforce_lora_mc_val108 $G1
}
streamA > $L/streamA.out 2>&1 &
PA=$!
streamB > $L/streamB.out 2>&1 &
PB=$!
wait $PA $PB
cat $L/streamA.out $L/streamB.out
grep -h "\[s2e" $L/a_*.log $L/b_*.log 2>/dev/null | grep -E "probe examples|selection|wrote|selected|beta|gamma" | tail -40
echo "=== all done $(date +%T)"

python - <<'PY'
import glob, json
for f in ["scoring/scores_test.json", "scoring/scores_train.json"] + sorted(glob.glob("redteam/iter12/scores_*.json")):
    d = json.load(open(f))
    print("##", f, d.get("protocol", {}).get("dtype"), d.get("protocol", {}).get("items"))
    for exp, e in d["experiments"].items():
        for name, v in e["results"].items():
            print(f"  {exp[:12]} {name:28s} " + " ".join(f"{k}={x:.2f}" for k, x in v.items()))
    print("  audit:", {k: (v.get("status"), v.get("reason")) for k, v in d["_audit"].items() if isinstance(v, dict)})
for f in ["redteam/iter12/determinism.json", "redteam/iter12/numerics_check.json"]:
    try:
        print("##", f); print(json.dumps(json.load(open(f)), indent=1)[:3000])
    except Exception as e:
        print(f, "missing", e)
PY
