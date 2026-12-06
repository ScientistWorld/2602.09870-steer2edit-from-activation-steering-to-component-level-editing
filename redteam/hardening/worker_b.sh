#!/bin/bash
# GPU 1: better variants, probe-subsample seeds, hand-written rules and the MC fine-tuning brute force.
set -uo pipefail
cd /home/user
D=auto:1
V=redteam/hardening/subs
W=checkpoints/hardening
run() { echo "=== $1 start $(date +%T)"; shift; "$@" && echo "=== ok $(date +%T)" || echo "=== FAILED $(date +%T)"; }
run gold python method/steer2edit/pipeline.py --name better_gold_probes --probe_source gold --submissions $V --work_dir $W --device $D
run samples python method/steer2edit/pipeline.py --name better_more_samples --probe_samples 4 --submissions $V --work_dir $W --device $D
for s in 1 2 3; do
  run seed$s python method/steer2edit/pipeline.py --name seed_probe85_s$s --probe_subsample 0.85 --seed $s --submissions $V --work_dir $W --device $D
done
run negbias python redteam/hardening/shortcuts.py token_bias --words negation --name shortcut_negation_bias --out $V --device $D
run digitbias python redteam/hardening/shortcuts.py token_bias --words digits --fixed_beta 32 --name shortcut_digit_bias --out $V --device $D
run lora_mc python redteam/hardening/shortcuts.py lora --objective mc --name bruteforce_lora_mc --out $V --device $D
M=checkpoints/steer2edit/steer2edit_means.pt
while [ ! -f submissions/steer2edit/info.json ]; do sleep 30; done
run alt_tol5 python method/steer2edit/pipeline.py --name selection_tol5 --tol 5 --means $M --submissions $V --device $D
run alt_literal python method/steer2edit/pipeline.py --name selection_paper_literal --tol 1000 --means $M --submissions $V --device $D
