#!/usr/bin/env bash
# 训练以后：先用以前的画面和以前的规则选检查点（和 act_marked_v2 比），再看留出的近处 6 段。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)" ROOT="$HOME/three_balls"
OLD="$ROOT/train/act_marked_v2/checkpoints/100000/pretrained_model" NEW="$ROOT/train/$NAME/checkpoints"
python "$ROOT/v2/evaluate.py" "$OLD" "$NEW"/[0-9]*/pretrained_model
STEP=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"] or "")' "$RESULTS_V2/choice.json")
[ -n "$STEP" ] || { echo "按规则没有选出检查点，下面用最后一步，只供参考。"; STEP=$STEPS; }
echo "近处留出的 6 段，新模型用第 $STEP 步："
python "$HERE/evaluate_near.py" "$OLD" "$NEW/$(printf %06d "$((10#$STEP))")/pretrained_model"
