"""所有路径和串口都在这里。
DATA 是仓库里保存的记录（标定、真机日志）；新的运行都写到 LOGS（outputs/ 不进 git）。
环境变量：FOLLOWER_PORT 指定从臂串口（见 configs/robot.env.example）；SO101_PYTHON 指定装了 mujoco 的 Python（标定脚本用它启动点桌面检查）。"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SIM = Path(__file__).resolve().parent.parent / "so101_house_sim"
DATA = REPO / "docs/experiments/house_drawing"
PICS = REPO / "assets/images/house_drawing"
LOGS = REPO / "outputs/house_drawing"
LOGS.mkdir(parents=True, exist_ok=True)
OLD_CAL, NEW_CAL = DATA / "calibration_backup_2026-12-23", DATA / "calibration_new_2026-12-23_0100"
VENV_PYTHON = ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
TOUCH_PYTHON = Path(os.environ.get("SO101_PYTHON", REPO / VENV_PYTHON))
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))


def record(name):
    """要读的记录：先找新的运行，再找仓库里保存的。"""
    return LOGS / name if (LOGS / name).exists() else DATA / name


def follower_port():
    """从臂串口。Linux 上没有默认值：/dev/ttyACM0 可能是主臂。"""
    port = os.environ.get("FOLLOWER_PORT") or ("COM4" if os.name == "nt" else None)
    if port is None:
        sys.exit("请先设置环境变量 FOLLOWER_PORT（从臂的 /dev/serial/by-id/... 路径）")
    return port
