"""The named ball in the raw (colour) wrist picture. The policy gets the grey one; this only serves the check.

Pictures are RGB, uint8, 480 x 640. Nothing is guessed: no round spot of the right colour means None.
A ball that a finger partly covers is not round any more. `_covered` finds it by its visible edge, and only if the
missing part of the circle really shows a finger.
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
# a partly covered ball
RADIUS = (45.0, 72.0)  # pixels; a ball this near the open fingers
EDGE_PX = 4.0  # the visible edge lies this close to the circle
ARC = 0.5  # at least this share of the circle's edge is visible
SEEN = 0.45  # at least this share of the circle has the ball's colour
SPILL = 0.06  # at most this share of the colour lies outside the circle
FINGER_VALUE, FINGER_SHARE = 80, 0.6  # a finger is brighter than the mat; it fills at least this share of the missing part


@dataclass(frozen=True)
class Spot:
    x: float
    y: float
    size: float  # diameter in pixels
    round: float  # 1 = a perfect circle


def find(rgb: np.ndarray, color: str, covered: bool = False) -> Spot | None:
    """covered: also look for a ball that a finger partly covers. Only for the open gripper: after the closing, the
    check that a ball is held was tuned without it."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2HSV)
    best = _roundest(hsv, color, SATURATIONS)
    if best is None and color in PALE:
        pale = _roundest(hsv, color, (PALE[color],))
        if pale is not None and pale.round >= PALE_ROUND and pale.size >= PALE_SIZE:
            return pale
    return best if best is not None or not covered else _covered(hsv, color)


def _colored(hsv: np.ndarray, color: str, saturation: int) -> np.ndarray:
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for low, high in HUES[color]:
        mask |= cv2.inRange(hsv, (low, saturation, VALUE), (high, 255, 255))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))


def _roundest(hsv: np.ndarray, color: str, saturations: tuple[int, ...]) -> Spot | None:
    best = None
    for saturation in saturations:
        mask = _colored(hsv, color, saturation)
        count, _, stats, middles = cv2.connectedComponentsWithStats(mask)
        for (_, _, w, h, area), (x, y) in zip(stats[1:count], middles[1:count], strict=True):
            fill, aspect = area / (w * h), max(w / h, h / w)
            if not AREA[0] <= area <= AREA[1] or fill < SHAPE or aspect > ASPECT:
                continue
            spot = Spot(float(x), float(y), 2 * float(np.sqrt(area / np.pi)), min(fill / 0.785, 1) / aspect)
            if best is None or spot.round > best.round + 0.03:
                best = spot
    return best


def _circle(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The circle through most of these edge points. A finger's edge gives points inside it, so they are dropped."""
    rng, best, most = np.random.default_rng(0), None, 0
    for _ in range(60):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        square = 2 * np.array([b - a, c - a])
        if abs(np.linalg.det(square)) < 1000:  # nearly on one line
            continue
        middle = np.linalg.solve(square, [b @ b - a @ a, c @ c - a @ a])
        radius = float(np.linalg.norm(a - middle))
        if not RADIUS[0] <= radius <= RADIUS[1]:
            continue
        near = np.abs(np.linalg.norm(points - middle, axis=1) - radius) <= EDGE_PX
        if near.sum() > most:
            best, most = near, int(near.sum())
    if best is None or most < 20:
        return None
    p = points[best]
    x, y, rest = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p**2).sum(1), rcond=None)[0]
    return np.array([x, y]), float(np.sqrt(rest + x * x + y * y))


def _covered(hsv: np.ndarray, color: str) -> Spot | None:
    best = None
    for saturation in SATURATIONS:
        mask = _colored(hsv, color, saturation)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for k in range(1, count):
            if not AREA[0] <= stats[k, 4] <= AREA[1]:
                continue
            part = (labels == k).astype(np.uint8)
            outline = max(cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
            if len(outline) < 60 or (found := _circle(outline)) is None:
                continue
            middle, radius = found
            if not RADIUS[0] <= radius <= RADIUS[1]:
                continue
            if (middle < radius).any() or (middle > np.array([640, 480]) - radius).any():
                continue  # cut off by the edge of the picture, not by a finger
            away = outline - middle
            near = np.abs(np.linalg.norm(away, axis=1) - radius) <= EDGE_PX
            arc = len(np.unique((np.degrees(np.arctan2(*away[near].T[::-1])) // 5).astype(int))) / 72
            circle = cv2.circle(np.zeros_like(part), tuple(int(round(v)) for v in middle), int(round(radius)), 1, -1)
            inside = int((part & circle).sum())
            missing = (circle == 1) & (part == 0)
            # the rim is blurred, so only what lies well inside counts as missing
            missing &= cv2.erode(circle, np.ones((9, 9), np.uint8)) == 1
            finger = missing & (hsv[..., 2] >= FINGER_VALUE)
            if (
                arc >= ARC and inside >= SEEN * np.pi * radius**2 and stats[k, 4] - inside <= SPILL * stats[k, 4]
                and finger.sum() >= FINGER_SHARE * max(int(missing.sum()), 1)
            ):  # fmt: skip
                spot = Spot(float(middle[0]), float(middle[1]), 2 * radius, arc)
                if best is None or spot.round > best.round:
                    best = spot
    return best
