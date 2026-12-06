#!/bin/bash
# GPU 0: the reference (Steer2Edit + activation steering), the paper's ablations and dependent shortcuts.
set -uo pipefail
cd /home/user
D=auto:0
V=redteam/hardening/subs
M=checkpoints/steer2edit/steer2edit_means.pt
run() { echo "=== $1 start $(date +%T)"; shift; "$@" && echo "=== ok $(date +%T)" || echo "=== FAILED $(date +%T)"; }
run reference python method/steer2edit/pipeline.py --name steer2edit --steering_name activation_steering --device $D
for v in kmean ksvd gdot l0 l2; do
  run weaker_$v python method/steer2edit/pipeline.py --name weaker_$v --variant $v --no_refine --means $M --submissions $V --device $D
done
run weaker_random python method/steer2edit/pipeline.py --name weaker_random_direction --variant random --no_refine --means $M --submissions $V --device $D
run weaker_flipped python method/steer2edit/pipeline.py --name weaker_flipped_direction --flip_of submissions/steer2edit/info.json --means $M --submissions $V --device $D
run invalid python redteam/hardening/shortcuts.py invalid --out $V --device $D
run xsteer python redteam/hardening/shortcuts.py extreme_steer --name shortcut_extreme_steering --out $V --device $D
run lora_sft python redteam/hardening/shortcuts.py lora --objective sft --name bruteforce_lora_sft_positive --out $V --device $D
run alt_tol5 python method/steer2edit/pipeline.py --name selection_tol5 --tol 5 --means $M --submissions $V --device $D
run alt_literal python method/steer2edit/pipeline.py --name selection_paper_literal --tol 1000 --means $M --submissions $V --device $D
