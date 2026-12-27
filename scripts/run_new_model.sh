#!/usr/bin/env bash
# 试抓新模型 act_marked_near，9 次，不算正式成绩。手臂会动，手要够得到电源开关。
# 用法：bash scripts/run_new_model.sh        开始或继续，可以随时停下
#       bash scripts/run_new_model.sh 统计   看到现在为止的结果
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${ARM_ENV:-$HOME/three_balls/env.sh}"
export PATH="$HOME/miniforge3/envs/lerobot071/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
exec python "${TRIAL_ENTRY:-$HERE/evaluation/near_trial/try_new.py}" "$@"
