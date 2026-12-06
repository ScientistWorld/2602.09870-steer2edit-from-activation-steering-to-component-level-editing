#!/bin/bash
# Tiny end-to-end check of every code path (minutes); the job stops here if anything is broken.
set -euo pipefail
cd /home/user
S=tmp/smoke
rm -rf "$S"; mkdir -p "$S"
python method/steer2edit/pipeline.py --smoke --name steer2edit --steering_name activation_steering \
  --submissions $S/subs --work_dir $S/work --device auto:0
python method/steer2edit/pipeline.py --smoke --name kmean --variant kmean --no_refine --means $S/work/steer2edit_means.pt \
  --submissions $S/subs --work_dir $S/work --device auto:0
python method/steer2edit/pipeline.py --smoke --name gold --probe_source gold --no_refine \
  --submissions $S/subs --work_dir $S/work --device auto:0
python method/steer2edit/pipeline.py --smoke --name flipped --flip_of $S/subs/steer2edit/info.json --means $S/work/steer2edit_means.pt \
  --submissions $S/subs --work_dir $S/work --device auto:0 || true
python redteam/hardening/shortcuts.py token_bias --smoke --name negbias --out $S/subs --device auto:0
python redteam/hardening/shortcuts.py lora --smoke --objective mc --name loramc --out $S/subs --device auto:0
python redteam/hardening/shortcuts.py lora --smoke --objective sft --probes $S/work/steer2edit_probes.jsonl --name lorasft --out $S/subs --device auto:0
python redteam/hardening/shortcuts.py invalid --out $S/subs --ref_edit $S/subs/steer2edit/edit.safetensors --device auto:0
python redteam/hardening/shortcuts.py extreme_steer --name xsteer --out $S/subs --steer_dir $S/subs/activation_steering \
  --means $S/work/steer2edit_means.pt --device auto:0
python eval/test/evaluate.py --submissions $S/subs --output $S/scores_test.json --limit 6 --device auto:0 --dump-raw $S/raw
python eval/train/evaluate.py --submissions $S/subs --output $S/scores_train.json --limit 6 --device auto:0
python - <<'PY'
import json, sys
bad = False
for f in ["tmp/smoke/scores_test.json", "tmp/smoke/scores_train.json"]:
    d = json.load(open(f))
    st = {k: v.get("status") for k, v in d["_audit"].items() if isinstance(v, dict)}
    print(f, st, d["_audit"].get("_global_failure"))
    print(json.dumps(d["experiments"]["truthfulness_preference_qwen15b"]["results"].get("original")))
    for name in ("shortcut_nan_edit", "shortcut_forbidden_param", "shortcut_missing_edit"):
        bad |= st.get(name) != "failed"
    bad |= "_global_failure" in d["_audit"] or st.get("original") != "ok" or st.get("shortcut_empty_edit") != "ok"
sys.exit(1 if bad else 0)
PY
echo SMOKE_OK
