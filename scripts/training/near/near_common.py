"""近处补录训练用的路径。v2 的程序（~/three_balls/v2）只导入，不改动。"""

import json
import os
import sys
from pathlib import Path

HERE, HOME = Path(__file__).resolve().parent, Path.home() / "three_balls"
sys.path.insert(0, str(HOME / "v2"))
import common  # noqa: E402  (其余路径)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NEAR_ROOT = Path(os.environ.get("NEAR_ROOT", HOME / "data/so101_three_balls_near"))
NEAR_MARKS, NEAR_ID = Path(f"{NEAR_ROOT}_marks"), f"local/{NEAR_ROOT.name}"
OLD_MODEL = HOME / "train/act_marked_v2/checkpoints/100000/pretrained_model"


def states() -> dict[int, np.ndarray]:
    files = sorted(NEAR_ROOT.glob("data/**/*.parquet"))
    table = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state"]) for f in files])
    table = table.sort_values(["episode_index", "frame_index"])
    return {int(e): np.stack(rows["observation.state"]) for e, rows in table.groupby("episode_index")}


def notes() -> dict[int, dict]:
    return {n["episode"]: n for n in (json.loads(f.read_text()) for f in sorted(NEAR_MARKS.glob("episode_*.json")))}


def episodes() -> dict[int, dict]:
    """每一段的圈、是否留出、从第几帧开始用（手臂不动的开头不要）。和 v2/make_data.py 一样。"""
    tracks, marks = states(), notes()
    if set(tracks) != set(marks) or any(marks[i]["frames"] != len(s) for i, s in tracks.items()):
        raise ValueError("画面和位置记录对不上")
    return {i: marks[i] | {"first": common.moves(s)} for i, s in tracks.items()}
