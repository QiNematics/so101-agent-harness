"""从前方相机的一张画面判断三个球在哪里。

只用颜色和形状，不用神经网络：球的颜色很鲜艳，盒子有一圈完整的黄边。
原则：缺一样证据就返回 UNKNOWN，不猜。
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from agent.results import Color, Place, Scene

# OpenCV 的 HSV：色相 0 到 179，饱和度和亮度 0 到 255。
# 每种颜色：最小和最大色相、最低饱和度。桌上的反光偏蓝但不鲜艳，所以蓝色要求更高。
BALLS = {Color.PINK: (160, 178, 60), Color.BLUE: (95, 112, 150), Color.GREEN: (50, 75, 80)}
YELLOW = (5, 34, 50)  # 粉球靠近时，黄边会映上一点红，所以下限放低
BALL_VALUE, RIM_VALUE = 60, 110
RIM_GAP = 11  # 像素；黄边上比它窄的断口会补上，手臂和夹爪比它宽得多
MIN_BALL_AREA = 150  # 像素；完整的球约 1500 到 2700
SECOND_BLOB = 0.25  # 第二大的同色块超过最大块的这个比例，就不判断
REFLECTION = 3  # 长宽比超过它的次要色块，当作球在盒子外壁上的倒影，不理会
MIN_BOX_AREA = 15000  # 像素；盒口约 26000


@dataclass(frozen=True)
class Seen:
    """判断的依据，供画图和排错用。"""

    scene: Scene
    centers: dict[Color, tuple[float, float]]
    box: np.ndarray | None  # 盒口内沿的轮廓；黄边不完整时为 None


def _mask(hsv: np.ndarray, color: tuple[int, int, int], value: int) -> np.ndarray:
    low, high, saturation = color
    return cv2.inRange(hsv, (low, saturation, value), (high, 255, 255))


def find_box(hsv: np.ndarray) -> np.ndarray | None:
    """黄边围成的洞就是盒口。手臂挡住一段黄边，洞就不封闭，返回 None。"""
    rim = _mask(hsv, YELLOW, RIM_VALUE)
    rim = cv2.morphologyEx(rim, cv2.MORPH_CLOSE, np.ones((RIM_GAP, RIM_GAP), np.uint8))
    contours, tree = cv2.findContours(rim, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = [c for c, t in zip(contours, tree[0], strict=True) if t[3] >= 0] if contours else []
    hole = max(holes, key=cv2.contourArea, default=None)
    if hole is None or cv2.contourArea(hole) < MIN_BOX_AREA:
        return None
    return cv2.convexHull(hole)  # 盒底的暖色阴影会吃掉洞的一角，盒口本身是凸的，用凸包补回来


def box_moved(box: np.ndarray | None) -> str:
    """盒子在画面里和录制时差多少，写成给人看的话；没有差别就返回空字符串。

    看球不需要这个检查，盒口每次都重新找。但模型是在录制时的画面上学的，相机转了可能抓得不准。
    范围来自 145 段录制中 37 段的首帧和末帧：中心 x 485 到 520，y 188 到 276，边的方向 82 到 90 度。
    """
    if box is None:
        return "看不全盒子的黄边"
    (x, y), _, angle = cv2.minAreaRect(box)
    turned = (angle - 85 + 45) % 90 - 45  # 方盒子转 90 度看起来一样
    notes = []
    if abs(turned) > 6:
        notes.append(f"斜了约 {abs(turned):.0f} 度")
    if not (475 <= x <= 530 and 178 <= y <= 286):
        notes.append(f"中心在 ({x:.0f}, {y:.0f})，录制时在 (485–520, 188–276)")
    return "和录制时比，盒子在画面里" + "，".join(notes) if notes else ""


def analyse(frame: np.ndarray) -> Seen:
    """frame 是 BGR 画面，640×480。"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    box, scene, centers = find_box(hsv), {}, {}
    for color, look in BALLS.items():
        mask = _mask(hsv, look, BALL_VALUE)
        count, _, stats, middle = cv2.connectedComponentsWithStats(mask)
        areas = stats[1:count, cv2.CC_STAT_AREA]
        order = np.argsort(areas)[::-1]
        if not len(order) or areas[order[0]] < MIN_BALL_AREA:  # 没看到
            scene[color] = Place.UNKNOWN
            continue
        sides = stats[1:count, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]]
        rivals = [i for i in order[1:] if sides[i].max() <= REFLECTION * sides[i].min()]
        if rivals and areas[rivals[0]] > SECOND_BLOB * areas[order[0]]:
            scene[color] = Place.UNKNOWN  # 有两块差不多大的同色东西，不知道哪块是球
            continue
        centers[color] = x, y = tuple(float(v) for v in middle[order[0] + 1])
        if box is None:
            scene[color] = Place.UNKNOWN
        elif cv2.pointPolygonTest(box, (x, y), False) >= 0:
            scene[color] = Place.IN_BOX
        else:
            scene[color] = Place.ON_MAT
    return Seen(scene, centers, box)


class FrontCamera:
    """agent.interfaces.Camera 的实现。连看几帧，结果一致才算数。"""

    def __init__(self, grab: Callable[[], np.ndarray], frames: int = 3):
        """grab 返回一张最新的 BGR 画面；拍不到时抛 HardwareFault。"""
        self.grab, self.frames = grab, frames

    def look(self) -> Scene:
        scenes = [analyse(self.grab()).scene for _ in range(self.frames)]
        return {
            c: scenes[0][c] if len({s[c] for s in scenes}) == 1 else Place.UNKNOWN for c in Color
        }
