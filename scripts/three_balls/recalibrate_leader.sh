#!/usr/bin/env bash
# 重新标定主臂。先备份整个校准文件夹，再开始。只在比较结果差得明显时使用。
set -euo pipefail
source "$(dirname "$0")/env.sh"

SRC=${HF_LEROBOT_CALIBRATION:-${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}/calibration}
BACKUP=$HOME/calibration_backup_$(date +%Y-%m-%d_%H%M%S)
cp -r "$SRC" "$BACKUP"
diff -r "$SRC" "$BACKUP"
echo "已备份到 $BACKUP"
echo "接下来出现 Press ENTER ... or type 'c' 时，输入 c 再按回车。只按回车不会重新标定。"

lerobot-calibrate \
  --teleop.type=so101_leader \
  --teleop.port="$LEADER_PORT" \
  --teleop.id="$LEADER_ID"
