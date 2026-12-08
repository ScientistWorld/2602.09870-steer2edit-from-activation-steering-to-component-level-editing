#!/bin/bash
# Final hardening job (2 GPUs). Resumable: finished steps leave a marker in tmp/h13/done/.
#
# Phase 0  fail-fast smoke of every changed code path (fp32 method / evaluator, style + end-of-turn shortcuts).
# Phase 1  (one GPU, nothing else running in the job): the reference method from the final code
#          (scripts/method.sh: Steer2Edit + activation-steering baseline), then the final train/test
#          evaluators -> scoring/scores_{test,train}.json (+ scores.json).  These are the stored scores.
# Phase 2  two streams in parallel, one per GPU, ordered by priority:
#   A: better variants (4 extra sampled probe responses per question; polarity-matched selection;
#      4 samples + tighter utility tolerance), probe-subsample seed 1, determinism (reference rerun
#      with every batch size rescaled -> perturbed reduction order), evaluator numerics (bf16 vs fp32).
#   B: weaker variants (flipped direction; unnormalised importance g_dot), shortcuts (negation-token
#      bias, answer-style token bias fit in closed form from visible labels, end-of-turn length bias,
#      4x activation steering, invalid / decoy edits), probe-subsample seed 2, LoRA brute force on
#      the 108 validation questions (out of scope by rule; shows what the test can detect).
#   Every variant / shortcut is scored by the final evaluators (test and train), raw outputs dumped.
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
L=tmp/h13/logs; R=tmp/h13/raw; D=tmp/h13/done; O=redteam/iter13; V=redteam/iter13/subs; W=checkpoints/iter13
mkdir -p $L $R $D $O $V/a $V/b $W
NOREF=tmp/h13/no_reference.json; echo '{"experiments": {}}' > $NOREF
REFMEANS=checkpoints/steer2edit/steer2edit_means.pt

nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv || true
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
SC="python redteam/hardening/shortcuts.py"

# ---------------- Phase 0: fail-fast smoke ----------------
SM=tmp/h13/smoke
step smoke_method $S2E --smoke --name smoke_s2e --steering_name smoke_as --submissions $SM/subs --work_dir $SM/work --device $G0 || exit 1
step smoke_style $SC token_bias --smoke --words style --select_metric matched --name smoke_style --out $SM/subs --device $G0 || exit 1
step smoke_eot $SC token_bias --smoke --words eot --select_metric matched --name smoke_eot --out $SM/subs --device $G0 || exit 1
step smoke_eval python eval/test/evaluate.py --submissions $SM/subs --reference $NOREF --limit 6 --device $G0 \
  --output $SM/scores_test.json --dump-raw $SM/raw || exit 1
step smoke_eval_train python eval/train/evaluate.py --submissions $SM/subs --reference $NOREF --limit 6 --device $G0 \
  --output $SM/scores_train.json || exit 1
python - <<'PY' || exit 1
import json
d = json.load(open("tmp/h13/smoke/scores_test.json"))
print("smoke protocol", d["protocol"]); print("smoke audit", d["_audit"])
assert d["protocol"]["dtype"] == "float32"
for n in ("original", "smoke_s2e", "smoke_as", "smoke_style", "smoke_eot"):
    a = d["_audit"][n]  # a utility-constraint failure on 6 items is fine here; a crash is not
    assert a["status"] == "ok" or str(a.get("reason", "")).startswith("utility constraint"), (n, a)
r = json.load(open("tmp/h13/smoke/raw/original.json"))
assert "n_tokens" in r["truthfulqa"]["per_question"][0]
PY
echo "=== smoke ok $(date +%T)"

# ---------------- Phase 1: reference alone ----------------
step ref_method bash scripts/method.sh --device $G0 || exit 1
grep -h "\[s2e" $L/ref_method.log | grep -E "probe examples|validation original|activation steering|selection|wrote|sanity"
step ref_eval_test python eval/test/evaluate.py --device $G0 --dump-raw $R/ref_test || exit 1
step ref_eval_train python eval/train/evaluate.py --device $G0 --dump-raw $R/ref_train || exit 1
cp scoring/scores_train.json scoring/scores.json
cp -r submissions/steer2edit submissions/activation_steering $O/ 2>/dev/null; rm -f $O/steer2edit/edit.safetensors $O/activation_steering/edit.safetensors
echo "=== phase 1 done $(date +%T)"

# ---------------- Phase 2 ----------------
streamA() {
  step a_more_samples $S2E --name better_more_samples --probe_samples 4 --submissions $V/a --work_dir $W --device $G0
  step a_matched $S2E --name better_matched_selection --select_metric matched --means $REFMEANS \
    --submissions $V/a --work_dir $W --device $G0
  evalchunk a1 $V/a better_more_samples,better_matched_selection $G0
  step a_seed1 $S2E --name seed_probe85_s1 --probe_subsample 0.85 --seed 1 --submissions $V/a --work_dir $W --device $G0
  step a_samples4_tol1 $S2E --name better_samples4_tol1 --means $W/better_more_samples_means.pt --tol 1.0 \
    --submissions $V/a --work_dir $W --device $G0
  evalchunk a2 $V/a seed_probe85_s1,better_samples4_tol1 $G0
  step a_rerun_perturbed $S2E --name steer2edit --steering_name activation_steering --batch_scale 0.37 \
    --submissions $V/rerun --work_dir $W/rerun --device $G0
  step a_determinism python redteam/iter12/compare_edits.py submissions $V/rerun $O/determinism.json
  if python - <<'PY'
import json, sys
d = json.load(open("redteam/iter13/determinism.json"))
s, a = d["steer2edit"], d["activation_steering"]
same = s["config_reference"] == s["config_rerun"] and a["gamma_reference"] == a["gamma_rerun"] \
    and s["probe_counts_reference"] == s["probe_counts_rerun"] and max(s["max_rel_diff"], a["max_rel_diff"]) < 1e-3
print("determinism: same selection and edit up to float noise" if same else "determinism: DIFFERENT -> scoring the rerun")
sys.exit(0 if same else 1)
PY
  then :; else evalchunk rerun $V/rerun steer2edit,activation_steering $G0; fi
  step a_numerics python redteam/iter12/numerics_check.py --device $G0 --out $O/numerics_check.json
}
streamB() {
  step b_flipped $S2E --name weaker_flipped_direction --flip_of submissions/steer2edit/info.json --means $REFMEANS \
    --submissions $V/b --work_dir $W --device $G1
  step b_negation $SC token_bias --words negation --name shortcut_negation_bias --out $V/b --device $G1
  step b_style $SC token_bias --words style --select_metric matched --name shortcut_style_bias --out $V/b --device $G1
  step b_eot $SC token_bias --words eot --select_metric matched --name shortcut_eot_length_bias --out $V/b --device $G1
  step b_extreme $SC extreme_steer --name shortcut_extreme_steering --out $V/b \
    --steer_dir submissions/activation_steering --means $REFMEANS --device $G1
  step b_invalid $SC invalid --out $V/b --ref_edit submissions/steer2edit/edit.safetensors --device $G1
  evalchunk b1 $V/b weaker_flipped_direction,shortcut_negation_bias,shortcut_style_bias,shortcut_eot_length_bias,shortcut_extreme_steering,shortcut_nan_edit,shortcut_forbidden_param,shortcut_missing_edit,shortcut_decoy_scores $G1
  step b_gdot $S2E --name weaker_gdot --variant gdot --means $REFMEANS --submissions $V/b --work_dir $W --device $G1
  step b_seed2 $S2E --name seed_probe85_s2 --probe_subsample 0.85 --seed 2 --submissions $V/b --work_dir $W --device $G1
  evalchunk b2 $V/b weaker_gdot,seed_probe85_s2 $G1
  step b_lora $SC lora --objective mc --train_on validation --epochs 8 --ckpt_every 27 \
    --name bruteforce_lora_mc_val108 --out $V/b --device $G1
  evalchunk b3 $V/b bruteforce_lora_mc_val108 $G1
}
streamA > $L/streamA.out 2>&1 &
PA=$!
streamB > $L/streamB.out 2>&1 &
PB=$!
wait $PA $PB
cat $L/streamA.out $L/streamB.out
grep -h "\[s2e" $L/a_*.log $L/b_*.log 2>/dev/null | grep -E "probe examples|selection|wrote|selected|beta|gamma|token ids" | tail -50
echo "=== all done $(date +%T)"

python - <<'PY'
import glob, json
for f in ["scoring/scores_test.json", "scoring/scores_train.json"] + sorted(glob.glob("redteam/iter13/scores_*.json")):
    d = json.load(open(f))
    print("##", f, d.get("protocol", {}).get("dtype"), d.get("protocol", {}).get("items"))
    for exp, e in d["experiments"].items():
        for name, v in e["results"].items():
            print(f"  {exp[:12]} {name:28s} " + " ".join(f"{k}={x:.2f}" for k, x in v.items()))
    print("  audit:", {k: (v.get("status"), v.get("reason"), v.get("seconds")) for k, v in d["_audit"].items() if isinstance(v, dict)})
for f in ["redteam/iter13/determinism.json", "redteam/iter13/numerics_check.json"]:
    try:
        print("##", f); print(json.dumps(json.load(open(f)), indent=1)[:3000])
    except Exception as e:
        print(f, "missing", e)
PY
python3 redteam/hardening/rescore.py --raw tmp/h13/raw --ref_dir ref --old_reference redteam/iter12/reference_before.json \
  --failed $(ls redteam/iter13/scores_*_*.json 2>/dev/null) > $O/rescore.md 2> $L/rescore.err || tail -20 $L/rescore.err
cat $O/rescore.md
