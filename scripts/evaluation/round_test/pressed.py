"""附加记录：手指压在球上几次，合拢检查救回来几次。只读日志，不影响成败，也不改 results.csv。

定义（第 2 次测试开始前定好）：
- 看模型每次想合拢的那一刻，检查还没有挪手。
- 球比录制时的平常位置往左右偏了 PRESSED_CM 以上，就算“手指压在球上”。第 1 次测试的 32 次里有 3 次，都在
  1.8 cm 以上，其余都不到 0.8 cm，界限是 1 cm。这是从腕部画面算出来的，不是量到的接触。
- “救回来”：这一次尝试里检查挪了手，而且球进了盒子。
- 日志里那一刻没有认出球的，再从录像里用能认“盖住一部分的球”的方法找一次；还找不到的单独数。

用法：python pressed.py        第 2 次测试
      ROUND_TEST=1 python pressed.py   第 1 次测试
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[3] / "src"), str(Path(__file__).resolve().parent)]
import round_test as r  # noqa: E402

from robot.grasp_check.arm import ball_place, local  # noqa: E402
from robot.grasp_check.guard import LINK  # noqa: E402
from robot.grasp_check.wrist import find  # noqa: E402

PRESSED_CM = 1.0


def sideways(joints, spot) -> float:
    """球比平常位置往盒子那边偏多少 cm，负数是另一边。"""
    q = np.array(joints, float)
    off = ball_place(q, np.array(spot, float)) - ball_place(q, np.array(LINK["target_px"], float))
    return float(local(q, np.r_[off, 0])[1])


def look_again(run: Path, color: str, now: float) -> list[float] | None:
    """从录像里找那一刻的球。录像右半边是腕部相机。"""
    times, video = np.load(run / "targets.npz")["time"], cv2.VideoCapture(str(run / "video.mp4"))
    video.set(cv2.CAP_PROP_POS_FRAMES, min(int(np.searchsorted(times, now)), len(times) - 1))
    ok, frame = video.read()
    ball = find(frame[:, 640:, ::-1].copy(), color, covered=True) if ok else None
    return None if ball is None else [ball.x, ball.y]


def tries(lines: list[dict], again=lambda color, now: None) -> list[dict]:
    """一轮日志里的每一次尝试：什么球，想合拢时偏多少（没认出球是 None），检查挪过手没有，成了没有。"""
    out, order, first, moved = [], iter(r.NAMES), None, False
    color = next(order)
    for x in lines:
        if x.get("check") == "closing planned" and first is None:
            first = x
        moved |= x.get("check") in ("step", "UP")
        if x.get("tool") == "pick_and_place" and color:
            ok = x["status"] == "ok"
            if first:
                spot = first["spot"] or again(color, first["time"])
                off = None if spot is None else sideways(first["joints"], spot)
                out.append({"color": color, "off": off, "moved": moved, "ok": ok})
            color, first, moved = next(order, None) if ok else color, None, False
    return out


def main() -> None:
    rows = [x for x in r.read(r.FOLDER) if r.verdict(x) != r.REDO]
    seen = []
    for x in rows:
        run = r.FOLDER / "runs" / x["编号"]
        lines = [json.loads(s) for s in (run / "log.jsonl").read_text().splitlines()]
        seen += [(x["轮"], t) for t in tries(lines, lambda color, now, run=run: look_again(run, color, now))]
    pressed = [(n, t) for n, t in seen if t["off"] is not None and abs(t["off"]) > PRESSED_CM]
    print(f"{len(rows)} 轮，模型想合拢 {len(seen)} 次。手指压在球上 {len(pressed)} 次，"
          f"其中检查救回来 {sum(t['moved'] and t['ok'] for _, t in pressed)} 次。没认出球 {sum(t['off'] is None for _, t in seen)} 次。")  # fmt: skip
    for n, t in pressed:
        print(f"  第 {n} 轮{r.NAMES[t['color']]}：往{'盒子那边' if t['off'] > 0 else '另一边'}偏 {abs(t['off']):.1f} cm，"
              f"{'检查挪了手' if t['moved'] else '没有挪手'}，{'进了盒子' if t['ok'] else '这一次没成'}")  # fmt: skip


if __name__ == "__main__":
    main()
