#!/usr/bin/env bash
# waits for the training to end, then tests the newest checkpoint first; no GPU work after 22:28
source ~/three_balls/env.sh; export PATH=$HOME/miniforge3/envs/lerobot071/bin:$PATH HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DEADLINE=22:26
cd ~/three_balls/check_smolvla; O=~/three_balls/train/smolvla_mix16k
while systemctl --user is-active -q smolvla-mix16k; do sleep 5; done
echo "training ended $(date)"; tr '\r' '\n' < $O.log | tail -3 | cut -c1-300
for c in $(ls -d $O/checkpoints/0* | sort -r); do
  left=$(( $(date -d "today 22:28" +%s) - $(date +%s) )); [ $left -gt 60 ] || { echo "no time left for $c"; continue; }
  echo "test $c $(date +%T)"; timeout --kill-after=5 $((left-10)) python -B test_text.py $c/pretrained_model res_$(basename $c).npz 2>&1 | tail -2
done
echo "tests ended $(date)"; CUDA_VISIBLE_DEVICES= python -B score.py $(ls -r res_0*.npz)
