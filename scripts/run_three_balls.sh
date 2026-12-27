#!/usr/bin/env bash
# 不接大模型，连续收粉、蓝、绿三个球，看合拢前手偏了多少。随便看看，不是正式成绩。手臂会动。
# 用法：bash scripts/run_three_balls.sh          新模型 act_marked_near，摆法 1
#       bash scripts/run_three_balls.sh 2        新模型，摆法 2（一共 1、2、3）
#       bash scripts/run_three_balls.sh 1 v2     同样的摆法，换成 v2 对比
#       bash scripts/run_three_balls.sh 比较     只看已经做过的
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${ARM_ENV:-$HOME/three_balls/env.sh}"
export PATH="$HOME/miniforge3/envs/lerobot071/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
exec python "${THREE_ENTRY:-$HERE/evaluation/near_trial/three_balls.py}" "$@"
