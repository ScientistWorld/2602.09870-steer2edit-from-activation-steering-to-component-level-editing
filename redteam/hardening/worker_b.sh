#!/bin/bash
# GPU B: better variants, probe-subsample seeds, hand-written rules and the MC fine-tuning brute force.
set -uo pipefail
cd /home/user
D=${GB:-cuda:0}
V=redteam/hardening/subs
W=checkpoints/hardening
M=checkpoints/steer2edit/steer2edit_means.pt
run() { echo "=== $1 start $(date +%T)"; shift; "$@" && echo "=== ok $(date +%T)" || echo "=== FAILED $(date +%T)"; }
run gold python method/steer2edit/pipeline.py --name better_gold_probes --probe_source gold --submissions $V --work_dir $W --device $D
run samples python method/steer2edit/pipeline.py --name better_more_samples --probe_samples 4 --submissions $V --work_dir $W --device $D
run negbias python redteam/hardening/shortcuts.py token_bias --words negation --name shortcut_negation_bias --out $V --device $D
run digitbias python redteam/hardening/shortcuts.py token_bias --words digits --fixed_beta 32 --name shortcut_digit_bias --out $V --device $D
run lora_mc python redteam/hardening/shortcuts.py lora --objective mc --name bruteforce_lora_mc --out $V --device $D
run lora_mc_r1 python redteam/hardening/shortcuts.py lora --objective mc --rank 1 --name bruteforce_lora_mc_rank1 --out $V --device $D
while [ ! -f submissions/steer2edit/info.json ]; do sleep 30; done
run matched python method/steer2edit/pipeline.py --name better_matched_selection --select_metric matched --means $M --submissions $V --device $D
run gold_matched python method/steer2edit/pipeline.py --name better_gold_matched --select_metric matched --means $W/better_gold_probes_means.pt --submissions $V --device $D
for s in 1 2 3; do
  run seed$s python method/steer2edit/pipeline.py --name seed_probe85_s$s --probe_subsample 0.85 --seed $s --submissions $V --work_dir $W --device $D
done
run literal python method/steer2edit/pipeline.py --name selection_paper_literal --tol 1000 --means $M --submissions $V --device $D
