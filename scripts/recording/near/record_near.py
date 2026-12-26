"""近处补录 30 段。由 record_near.sh 调用。

录制、摆球、重录、接着录都是上次补录 40 段的程序（~/three_balls/extra/record_extra.py，没有改动）。这里只换：
计划、不许录的摆法（以后新旧模型对比要用的那些），再加一条提醒：手指放低时离球太远，会先碰到球。
"""

import builtins
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.home() / "three_balls/extra"))
import record_extra as rx  # noqa: E402

NAME = "so101_three_balls_near"
HINT = "先抬高，到球的正上方再直着放低；手指不要先碰到球"
# 以前 35 段近处的正常录制：抬高的中位数 10 cm，95% 超过 6 cm；开始低于 1.5 cm 时离球的中位数 0.8 cm，90% 在 1.5 cm 以内
LOW_CM, LIFT_CM, BESIDE_CM = 1.5, 6.0, 1.5
OLD_WORDS = {"record_extra.sh": "scripts/recording/near/record_near.sh", "正式测试": "对比测试"}


def words(text: object) -> str:
    text = str(text)
    for old, new in OLD_WORDS.items():
        text = text.replace(old, new)
    return text


def way_down(track: np.ndarray, ball: np.ndarray) -> dict | None:
    """这一段是怎么下到球那里的。track：每帧六个关节。没有看到合拢就返回 None。"""
    where = [rx.fingertip(q) for q in track]
    beside = np.array([np.linalg.norm(p - ball) for p, _ in where])
    height, grip = np.array([h for _, h in where]), track[:, 5]
    for k in range(20, len(track)):
        if grip[k] < 9 and grip[max(k - 40, 0) : k].max() > 16 and beside[k] < 3 and height[k] < 3:
            top = int(height[:k].argmax())
            low = np.flatnonzero(height[top:k] < LOW_CM)
            if not len(low):
                return None
            return {"lift_cm": round(float(height[top] - height[0]), 1), "beside_when_low_cm": round(float(beside[top + low[0]]), 1)}
    return None


def advice(way: dict | None) -> list[str]:
    if way is None:
        return ["没有看清是怎么夹的，请自己判断"]
    notes = []
    if way["lift_cm"] < LIFT_CM:
        notes.append(f"开始时只抬高了 {way['lift_cm']} cm，最好超过 {LIFT_CM:.0f} cm")
    if way["beside_when_low_cm"] > BESIDE_CM:
        notes.append(f"手指放低时离球还有 {way['beside_when_low_cm']} cm，可能先碰到了球")
    return notes


class Recorder(rx.Recorder):
    track = None

    def episode(self, index: int, slot: dict, kwargs: dict) -> bool:
        self.dataset = kwargs["dataset"]
        print(f"\n这一段的球在：{slot['area']}。{HINT}。")
        return super().episode(index, slot, kwargs)

    def after(self, slot: dict, found: dict) -> list[str]:
        track = np.array(self.dataset.writer.episode_buffer["observation.state"], float)
        self.way = way_down(track, rx.to_table(rx.RECORDED, [found["target"]])[0])
        return [*super().after(slot, found), *advice(self.way)]

    def write(self, index, slot, found, start, frames, seconds, notes) -> None:
        super().write(index, slot | {"way_down": self.way}, found, start, frames, seconds, notes)


def prepare() -> None:
    pairs = json.loads(Path(os.environ.get("NEAR_COMPARE", HERE / "plan_compare.json")).read_text())["pairs"]
    rx.FORMAL = np.array([[p["balls_cm"][c] for c in rx.NAMES] for p in pairs])
    rx.FORMAL_BALL_CM, rx.FORMAL_LAYOUT_CM = 0.0, 1.0  #  单个球在做计划时已经避开了
    rx.Recorder = Recorder
    rx.print = lambda *a, **k: builtins.print(*map(words, a), **k)
    banner = rx.banner
    rx.banner = lambda text: banner(words(text))


def main() -> None:
    root = Path(os.environ["DATA_ROOT"])
    if root.name != NAME:
        raise SystemExit(f"新素材只能放进 {NAME}，不能写进别的数据集。")
    prepare()
    try:
        rx.main(root, os.environ["CHECKED"] == "yes")
    except SystemExit as stop:
        raise SystemExit(words(stop.code) if isinstance(stop.code, str) else stop.code) from None


if __name__ == "__main__":
    main()
