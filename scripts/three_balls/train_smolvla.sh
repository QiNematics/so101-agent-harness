#!/usr/bin/env bash
# SmolVLA fine-tuning on the mixed three-ball episodes (local only, offline, nothing is uploaded).
# Leaves out episodes 0-49 (pink only). Log: ~/three_balls/train/smolvla_mix16k.log
set -eo pipefail
source "$HOME/three_balls/env.sh"
export PATH="$HOME/miniforge3/envs/lerobot071/bin:$PATH" PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
OUT="$HOME/three_balls/train/smolvla_mix16k"
[ -e "$OUT" ] && { echo "$OUT already exists, not starting"; exit 1; }
exec > "$HOME/three_balls/train/smolvla_mix16k.log" 2>&1

LEFT=$(( $(date -d "today 22:20" +%s) - $(date +%s) ))   # hard stop at 22:20 tonight
[ "$LEFT" -gt 0 ] || { echo "after 22:20, not starting"; exit 1; }
echo "start $(date), hard stop in $LEFT s"
exec timeout --signal=INT --kill-after=30 "$LEFT" lerobot-train --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false --policy.scheduler_decay_steps=16000 --dataset.repo_id="$DATASET" --dataset.root="$DATA_ROOT" --dataset.exclude_episodes="[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49]" --rename_map="$RENAME" --batch_size=32 --steps=16000 --save_freq=4000 --trackio.enable=false --trackio.push_to_hub=false --output_dir="$OUT" --job_name=smolvla_mix16k
