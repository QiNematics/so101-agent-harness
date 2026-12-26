#!/usr/bin/env bash
# 三球收纳的成功率测试：10 轮，每轮三个球。手臂会动，手要够得到电源开关。
# 用法：bash scripts/run_round_test.sh          开始或继续，可以随时停下，再运行会接着做
#       bash scripts/run_round_test.sh 第5轮    单独试以前失败过的球，逐步模式，不算成绩；还有 第7轮、第7轮蓝球、回家路线
#       bash scripts/run_round_test.sh 练习     先走一遍流程，不算成绩
#       bash scripts/run_round_test.sh 统计     看进度，做完以后看结果
#       bash scripts/run_round_test.sh 冻结     正式开始前运行一次，以后程序不能再改
# 现在是第 2 次测试。看第 1 次的成绩：ROUND_TEST=1 bash scripts/run_round_test.sh 统计
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${ARM_ENV:-$HOME/three_balls/env.sh}"
export PATH="$HOME/miniforge3/envs/lerobot071/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
exec python "${ROUND_ENTRY:-$HERE/evaluation/round_test/round_test.py}" "$@"
