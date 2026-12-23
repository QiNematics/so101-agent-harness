#!/usr/bin/env bash
# usage: bash record.sh <colour> <new episodes>
set -euo pipefail
source "$(dirname "$0")/env.sh"
COLOR=$1
COUNT=$2
RESUME=false
if [ -f "$DATA_ROOT/meta/info.json" ]; then RESUME=true; fi
lerobot-record --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" --robot.cameras="$CAMERAS" --robot.max_relative_target='{shoulder_pan: 15, shoulder_lift: 15, elbow_flex: 15, wrist_flex: 15, wrist_roll: 15, gripper: 100}' --teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="$LEADER_ID" --dataset.repo_id="$DATASET" --dataset.root="$DATA_ROOT" --dataset.no_stamp=true --dataset.single_task="Put the $COLOR ball into the box" --dataset.num_episodes="$COUNT" --dataset.episode_time_s=30 --dataset.reset_time_s=30 --dataset.fps=30 --dataset.streaming_encoding=true --dataset.encoder_threads=2 --dataset.push_to_hub=false --display_data=true --resume=$RESUME
