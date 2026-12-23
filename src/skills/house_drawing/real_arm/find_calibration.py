"""找出 LeRobot 正在用的从臂标定文件，只读，不连接手臂，不改任何文件。只用 Python 自带的库。
Finds the LeRobot follower calibration file on this computer. Read-only; standard library only.
用法 / usage: python find_calibration.py [文件夹 folder]"""

import json, os, sys
from pathlib import Path

R = Path(__file__).resolve().parents[4] / "docs/experiments/house_drawing"
key = lambda d: {n: (c["homing_offset"], c["range_min"], c["range_max"]) for n, c in d.items()}
KNOWN = {
    "旧标定 OLD": key(
        json.loads((R / "calibration_backup_2026-12-23/follower_old.json").read_text())
    ),
    "新标定 NEW": key(
        json.loads((R / "calibration_new_2026-12-23_0100/follower.json").read_text())
    ),
}
home = Path(
    os.getenv(
        "HF_LEROBOT_HOME",
        Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface")) / "lerobot",
    )
).expanduser()
folder = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(os.getenv("HF_LEROBOT_CALIBRATION", home / "calibration")).expanduser()
)
files = sorted(folder.rglob("*.json"))
print("查找 searching:", folder)
for f in files:
    try:
        v = key(json.loads(f.read_text()))
    except (ValueError, KeyError, TypeError, AttributeError):
        v = None
    print(
        next((n for n, k in KNOWN.items() if k == v), "其他 other"), "|", f, "| robot.id =", f.stem
    )
if not files:
    print("没有找到标定文件 no calibration file found")
