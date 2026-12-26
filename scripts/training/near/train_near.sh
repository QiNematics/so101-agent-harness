#!/usr/bin/env bash
# 训练 act_marked_near，然后自动做离线测试。成功以后备份到 Google Drive。不碰手臂，终端可以关掉。
# 用法：bash train_near.sh 检查 | 开始 | 进度 | 停止
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)" ROOT="$HOME/three_balls"
export NAME=act_marked_near UNIT=act-marked-near RESULTS_V2="$ROOT/check_marked_near" STEPS=100000 MINUTES=165
export TRAIN="bash $HERE/train.sh" EVALUATE="bash $HERE/evaluate.sh" PLAN=true BACKUP="$HERE/backup.sh"
case "${1:-检查}" in
  检查 | 开始)
    mkdir -p "$RESULTS_V2"
    [ -f "$RESULTS_V2/cases.npz" ] || cp "$ROOT/check_marked_v2/cases.npz" "$RESULTS_V2/" # 同样的画面，和 v2 可以比
    PYTHONDONTWRITEBYTECODE=1 "$HOME/miniforge3/envs/lerobot071/bin/python" "$HERE/check_near.py" 30 || { echo "没有开始：新素材要先看一下。"; exit 1; } ;;
esac
[ "${1:-}" = 进度 ] && [ -f "$RESULTS_V2/备份.txt" ] && cat "$RESULTS_V2/备份.txt"
bash "$ROOT/train_marked_v2.sh" "${1:-检查}" | sed "s|bash $ROOT/train_marked_v2.sh|bash $HERE/train_near.sh|"
