"""The named ball in the raw (colour) wrist picture. The policy gets the grey one; this only serves the check.

Pictures are RGB, uint8, 480 x 640. Nothing is guessed: no round spot of the right colour means None.
"""

from dataclasses import dataclass

import cv2
import numpy as np

HUES = {"pink": ((158, 179), (0, 8)), "blue": ((95, 122),), "green": ((38, 85),)}
SATURATIONS = (70, 110, 150, 50)  # the light changes a lot, so several limits are tried and the roundest spot wins
VALUE = 35
AREA = (2500, 22000)  # pixels; 4000 to 16000 in the last five seconds before a recorded grasp
# A pink ball in too much light is nearly white (saturation about 50; seen on 25 Dec 2026). Only if nothing else is found,
# and only a large and very round spot: without this, grippers and the box give wrong pink spots.
PALE = {"pink": 35}
PALE_ROUND, PALE_SIZE = 0.85, 90.0
SHAPE = 0.62  # area / area of the enclosing box; a full circle has 0.785, a finger in front takes some away
ASPECT = 1.6


@dataclass(frozen=True)
class Spot:
    x: float
    y: float
    size: float  # diameter in pixels
    round: float  # 1 = a perfect circle


def find(rgb: np.ndarray, color: str) -> Spot | None:
    hsv = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2HSV)
    best = _roundest(hsv, color, SATURATIONS)
    if best is None and color in PALE:
        pale = _roundest(hsv, color, (PALE[color],))
        if pale is not None and pale.round >= PALE_ROUND and pale.size >= PALE_SIZE:
            return pale
    return best


def _roundest(hsv: np.ndarray, color: str, saturations: tuple[int, ...]) -> Spot | None:
    best = None
    for saturation in saturations:
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for low, high in HUES[color]:
            mask |= cv2.inRange(hsv, (low, saturation, VALUE), (high, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        count, _, stats, middles = cv2.connectedComponentsWithStats(mask)
        for (_, _, w, h, area), (x, y) in zip(stats[1:count], middles[1:count], strict=True):
            fill, aspect = area / (w * h), max(w / h, h / w)
            if not AREA[0] <= area <= AREA[1] or fill < SHAPE or aspect > ASPECT:
                continue
            spot = Spot(float(x), float(y), 2 * float(np.sqrt(area / np.pi)), min(fill / 0.785, 1) / aspect)
            if best is None or spot.round > best.round + 0.03:
                best = spot
    return best
