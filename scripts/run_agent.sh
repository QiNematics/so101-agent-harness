#!/usr/bin/env bash
# 收球 Agent，真机。手臂会动，手要够得到电源开关。
# 用法：bash scripts/run_agent.sh [粉 蓝 绿] [--tries 4] [--step] [--no-check]
#       bash scripts/run_agent.sh --order "留下粉球，其他都收"   由大模型安排，你先确认目标，手臂才动
#         --step      合拢前检查每次挪手之前，都等你按 Enter
#         --miss-first  只用于测试：第一次故意夹空，再看它自己重试；要写一个颜色，加 --step
#         --no-check  不用合拢前检查，只用于对照
#       以前的模型：--model act_marked --checkpoint 40000 --no-check
#       bash scripts/run_agent.sh --look     只看画面，不连接手臂
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${ARM_ENV:-$HOME/three_balls/env.sh}"
export PATH="$HOME/miniforge3/envs/lerobot071/bin:$PATH" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
exec python "${ENTRY:-$HERE/run_agent.py}" "$@"
