#!/bin/bash
# Review reruns, one GPU each, from copies of the final code without checkpoints/ (Qwen2.5-1.5B-Instruct bound read-only).
cd /home/user
# copy 1: stored submissions (Steer2Edit reference, activation steering) and the unedited model through the hidden test
bash scripts/evaluate_test.sh --device cuda:0 && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: the reference recipe on a new 85% probe subsample (seed 3) and the review probe (the paper's random
# component-selection ablation), scored with the reference
mkdir -p tmp; echo '{"experiments": {}}' > tmp/noref.json
S2E="python method/steer2edit/pipeline.py"; SUB=/home/user/vsubs
$S2E --name vprobe_random --variant random --submissions $SUB --work_dir vwork_r --device cuda:0
$S2E --name vseed_probe85_s3 --probe_subsample 0.85 --seed 3 --submissions $SUB --work_dir vwork_s3 --device cuda:0
cp -r submissions/steer2edit $SUB/steer2edit
python eval/test/evaluate.py --submissions $SUB --reference tmp/noref.json --device cuda:0 --output redteam/review/vvariants_test.json
# copy 2: the reference pipeline from scratch, then the hidden test
rm -rf submissions/steer2edit submissions/activation_steering
bash scripts/method.sh --device cuda:0
bash scripts/evaluate_test.sh --device cuda:0 && cp scoring/scores_test.json redteam/review/vfresh_test.json
