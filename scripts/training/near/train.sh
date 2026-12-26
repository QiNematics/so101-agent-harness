#!/usr/bin/env bash
# 由 ~/three_balls/v2/run.sh 调用。选项和 act_marked_v2 完全一样，只换训练程序。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
STEPS=${STEPS:-100000}
exec python "$HERE/train_near.py" --dataset.repo_id="$DATASET" --dataset.root="$DATA_ROOT" \
  --dataset.exclude_episodes="$(tr -d ' \n' < "$HOME/three_balls/mark/holdout.json")" --policy.type=act --policy.device="${DEVICE:-cuda}" \
  --policy.push_to_hub=false --trackio.enable=false --trackio.push_to_hub=false --batch_size="${BATCH:-8}" --steps="$STEPS" \
  --save_freq=$((STEPS / 5)) --output_dir="${OUT_DIR:-$HOME/three_balls/train/$NAME}" --job_name="$NAME"
