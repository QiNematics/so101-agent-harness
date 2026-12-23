#!/usr/bin/env bash
# 用法：bash record_mix.sh <摆法数>     例：bash record_mix.sh 8   （8 个摆法 × 3 种颜色 = 24 段）
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
export LAYOUTS=$1

RESUME=false
if [ -f "$DATA_ROOT/meta/info.json" ]; then RESUME=true; fi

python record_mix.py \
  --robot.type=so101_follower \
  --robot.port="$FOLLOWER_PORT" \
  --robot.id="$FOLLOWER_ID" \
  --robot.cameras="$CAMERAS" \
  --robot.max_relative_target='{shoulder_pan: 15, shoulder_lift: 15, elbow_flex: 15, wrist_flex: 15, wrist_roll: 15, gripper: 100}' \
  --teleop.type=so101_leader \
  --teleop.port="$LEADER_PORT" \
  --teleop.id="$LEADER_ID" \
  --dataset.repo_id="$DATASET" \
  --dataset.root="$DATA_ROOT" \
  --dataset.no_stamp=true \
  --dataset.single_task="set per episode by record_mix.py" \
  --dataset.num_episodes=$((LAYOUTS * 3)) \
  --dataset.episode_time_s=45 \
  --dataset.reset_time_s=60 \
  --dataset.fps=30 \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.push_to_hub=false \
  --display_data=true \
  --resume=$RESUME
