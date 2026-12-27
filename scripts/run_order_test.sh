#!/usr/bin/env bash
# 大模型版本的真机测试：10 条指令，每条一次。手臂会动，手要够得到电源开关。
# 用法：bash scripts/run_order_test.sh          开始或继续，可以随时停下，再运行会接着做
#       bash scripts/run_order_test.sh 练习     先走一遍流程，不算成绩
#       bash scripts/run_order_test.sh 统计     看进度，做完以后看结果
#       bash scripts/run_order_test.sh 冻结     正式开始前运行一次，以后程序不能再改
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${ARM_ENV:-$HOME/three_balls/env.sh}"
export PATH="$HOME/miniforge3/envs/lerobot071/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
exec python "${ORDER_ENTRY:-$HERE/evaluation/order_test/order_test.py}" "$@"
