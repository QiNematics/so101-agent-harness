"""把盒子里已有的球从模型的前方画面里抹掉。

为什么：145 段录制开始时盒子都是空的，球只在放好以后才出现在盒子里，接着手臂就回家。
所以模型一看到盒子里有球，就倾向于停下或回家。真机上收第二个球时手臂停在半路，就是这个原因：
同一张画面只把盒子里的球抹掉，模型就继续往前走（见 docs/ball_tools.zh-CN.md）。

只改给模型看的画面。判断球在哪里、录像和给人看的图都用原来的画面。
"""

import cv2
import numpy as np

from perception.balls import BALL_VALUE, BALLS, find_box

MIN_SATURATION = 40  # 球的边缘和暗处没有中间鲜艳，所以比找球时放宽
MIN_VALUE = 40
GROW = 9  # 像素；连同绒毛和贴着球的影子一起抹掉
MIN_AREA = 60  # 像素；比它小的是噪点
FILL_RADIUS = 5
NEAR = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GROW, GROW))
HOLES = np.ones((25, 25), np.uint8)  # 像素；补上球心反光留下的洞


def _hsv(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2HSV)


def _coloured(hsv: np.ndarray, hue: tuple[int, int]) -> np.ndarray:
    return cv2.inRange(hsv, (hue[0], MIN_SATURATION, MIN_VALUE), (hue[1], 255, 255))


class EmptyBox:
    """手臂动之前看一次盒子，记下里面有哪些球，之后每一帧都把它们换成盒子的颜色。

    只换“这个位置原来是球，现在也还是球的颜色”的地方，所以伸到盒子上方的手臂不会被抹掉。
    新放进去的球不在记录里，会照常出现：模型要靠它知道已经放好了。
    """

    def __init__(self, frames: list[np.ndarray]):
        """frames 是手臂在起始姿势时的前方画面（RGB）。黄边偶尔会有一帧看不全，所以用最后一张看得全的。"""
        self.balls: list[tuple[np.ndarray, tuple[int, int]]] = []  # （位置，色相范围）
        seen = ((f, hsv, find_box(hsv)) for f in reversed(frames) for hsv in [_hsv(f)])
        first, hsv, box = next((s for s in seen if s[2] is not None), (None, None, None))
        if box is None:
            raise ValueError("看不全盒子的黄边")
        inside = cv2.fillConvexPoly(np.zeros(first.shape[:2], np.uint8), box, 255)
        everything = np.zeros_like(inside)
        for low, high, saturation in BALLS.values():
            vivid = cv2.inRange(hsv, (low, saturation, BALL_VALUE), (high, 255, 255)) & inside
            if cv2.countNonZero(vivid) < MIN_AREA:
                continue
            # 从鲜艳的部分往外长到整个球，不带上别处颜色相近的反光
            count, labels = cv2.connectedComponents(_coloured(hsv, (low, high)) & inside)
            sizes = np.bincount(labels[vivid > 0], minlength=count)
            keep = [i for i in range(1, count) if sizes[i] >= MIN_AREA]
            if not keep:
                continue
            # 球心反光，颜色会超出范围，所以取凸包，不留洞
            points = cv2.findNonZero(np.isin(labels, keep).astype(np.uint8))
            spot = cv2.fillConvexPoly(np.zeros_like(inside), cv2.convexHull(points), 255)
            spot = cv2.dilate(spot, NEAR) & inside
            self.balls.append((spot, (low, high)))
            everything |= spot
        self.clean = first
        if self.balls:
            self.clean = cv2.inpaint(first, everything, FILL_RADIUS, cv2.INPAINT_TELEA)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        if not self.balls:
            return rgb
        hsv, out = _hsv(rgb), rgb.copy()
        for spot, hue in self.balls:
            now = cv2.morphologyEx(_coloured(hsv, hue) & spot, cv2.MORPH_CLOSE, HOLES)
            now = cv2.dilate(now, NEAR) & spot
            out[now > 0] = self.clean[now > 0]
        return out
