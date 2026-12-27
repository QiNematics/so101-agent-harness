"""order_test.py，但摆球画面不开窗口也不开相机：直接当作已经摆好。VIEWS 是最多摆几次，之后当作窗口关了。"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/evaluation/order_test"))
import order_test  # noqa: E402
from pose import find_camera  # noqa: E402

left = int(os.environ["VIEWS"])
video = cv2.VideoCapture(str(next((Path.home() / "three_balls/tries").glob("*_pink_*")) / "video.mp4"))
FRAME = video.read()[1][:, :640].copy()


def view(title, camera=None, things=None, layout=None):
    global left
    print(f"[画面] {title}", flush=True)
    if layout is None:
        return FRAME, SimpleNamespace(camera=find_camera(FRAME), things=np.zeros(6))
    left -= 1
    return (FRAME, SimpleNamespace(away_cm=dict.fromkeys(layout, 0.4))) if left >= 0 else None


try:
    order_test.main(view)
except (KeyboardInterrupt, EOFError):
    print("\n停下了。再运行一次会接着做。")
