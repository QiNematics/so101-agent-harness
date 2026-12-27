"""try_new.py，但摆球画面不开窗口也不开相机：直接当作已经摆好。要抓的颜色告诉模拟的手臂。"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/evaluation/near_trial"))
import try_new  # noqa: E402

video = cv2.VideoCapture(str(next((Path.home() / "three_balls/tries").glob("*_pink_*")) / "video.mp4"))
FRAME = video.read()[1][:, :640].copy()


def view(title, camera=None, things=None, layout=None):
    print(f"[画面] {title}", flush=True)
    if layout is None:
        return FRAME, SimpleNamespace(camera=np.zeros(7), things=np.zeros(6))
    os.environ["ORDER"] = next(c for c, n in try_new.NAMES.items() if n in title)
    return FRAME, SimpleNamespace(away_cm=dict.fromkeys(layout, 0.4))


try:
    try_new.main(view)
except (KeyboardInterrupt, EOFError):
    print("\n停下了。再运行一次会接着做。")
