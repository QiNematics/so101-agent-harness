#!/usr/bin/env bash
# 近处补录 30 段。可以随时停，再运行会接着录。从臂会跟着主臂动，手要够得到电源开关。
# 用法：bash record_near.sh            前 5 段，录完自动停下，等检查
#       bash record_near.sh checked    检查过以后，录第 6 到 30 段
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HOME/three_balls"
case "${1:-}" in
  "") export CHECKED=no ;;
  checked) export CHECKED=yes ;;
  *) echo "用法：bash record_near.sh 或 bash record_near.sh checked"; exit 1 ;;
esac
source "${ARM_ENV:-./env.sh}"
export PATH="$HOME/miniforge3/envs/lerobot071/bin:$PATH"
# 新的文件夹，不碰原来的 145 段和上次补录的 40 段
export DATASET=local/so101_three_balls_near
export DATA_ROOT=${NEAR_DATA:-$HOME/three_balls/data}/so101_three_balls_near
export EXTRA_PLAN=${NEAR_PLAN:-$HERE/plan_near.json}

# 段数、是否接着录，由 record_extra.py 加上；时间也在那里定
python "${EXTRA_ENTRY:-$HERE/record_near.py}" \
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
  --dataset.single_task="set per episode by record_extra.py" \
  --dataset.fps=30 \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.push_to_hub=false \
  --display_data="${EXTRA_DISPLAY:-true}"
