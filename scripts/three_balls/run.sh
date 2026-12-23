#!/usr/bin/env bash
# usage: bash run.sh <model dir> [extra options]
set -euo pipefail
source "$(dirname "$0")/env.sh"
MODEL=$1
shift
lerobot-rollout --strategy.type=base --policy.path="$MODEL" --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" --robot.cameras="$CAMERAS" --robot.max_relative_target='{shoulder_pan: 15, shoulder_lift: 15, elbow_flex: 15, wrist_flex: 15, wrist_roll: 15, gripper: 100}' --task="Put the pink ball into the box" --interactive=true "$@"
