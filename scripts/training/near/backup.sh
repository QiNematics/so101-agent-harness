#!/usr/bin/env bash
# 由 v2/run.sh 在训练和离线测试都成功、“全部完成”写好以后调用。把新增的东西备份到 Qi 的 Google Drive。
# 结果单独写在 备份.txt；成功或失败都不影响训练的状态文件。
FILE="$RESULTS_V2/备份.txt"
say() { echo "$(date '+%m-%d %H:%M') $*" >> "$FILE"; }
say "备份开始"
bash "${DRIVE:-$HOME/three_balls/backup_drive.sh}" 自动 "$FILE" || say "备份到 Google Drive 没有完成：没有启动。再试：bash ~/three_balls/backup_drive.sh"
exit 0
