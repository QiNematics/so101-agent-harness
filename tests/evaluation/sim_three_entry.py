"""three_balls.py，但摆球画面不开窗口也不开相机。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/evaluation/near_trial"))
import three_balls  # noqa: E402

video = cv2.VideoCapture(str(next((Path.home() / "three_balls/tries").glob("*_pink_*")) / "video.mp4"))
FRAME = video.read()[1][:, :640].copy()
three_balls.main(lambda title, *_: (print(f"[画面] {title}", flush=True), (FRAME, SimpleNamespace(away_cm={})))[1])
