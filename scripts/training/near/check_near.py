"""检查录好的近处素材：数据完整、画面能读、每段都夹住并放进盒子。只读。用法：check_near.py [应有几段]"""

import json
import sys

import cv2
import numpy as np
from near_common import NEAR_MARKS, NEAR_ROOT, episodes, states  # noqa: I001

from common import closing
from pose import RECORDED, to_table
from record_extra import NAMES, check_saved, directions, fingertip


def main(expected: int | None) -> int:
    lengths = check_saved(NEAR_ROOT, NEAR_MARKS)
    info = json.loads((NEAR_ROOT / "meta/info.json").read_text())
    wrong, tracks, table = [], states(), episodes()
    if expected is not None and len(lengths) != expected:
        wrong.append(f"应有 {expected} 段，实际 {len(lengths)} 段")
    if [len(tracks[i]) for i in sorted(tracks)] != lengths or info["total_frames"] != sum(lengths):
        wrong.append("帧数对不上")
    plan = json.loads((NEAR_MARKS / "plan.json").read_text())["episodes"]
    for camera in ("front", "wrist"):
        n, light = 0, []
        for f in sorted((NEAR_ROOT / f"videos/observation.images.{camera}").glob("**/*.mp4")):
            video = cv2.VideoCapture(str(f))
            while video.grab():
                n += 1
                if n % 300 == 1:
                    light.append(video.retrieve()[1].mean())
        print(f"{camera}：{n} 帧能读，平均亮度 {np.mean(light):.0f}（{min(light):.0f} 到 {max(light):.0f}）")
        if n != sum(lengths):
            wrong.append(f"{camera} 的视频帧数不对")
    print("段  球  范围          秒  抬高  放低时离球  合拢时：往远处  往盒子  提醒")
    for i, e in table.items():
        s, slot = tracks[i], plan[i]
        ball = to_table(RECORDED, [e["ring_px"]])[0]
        k, (out, side) = closing(s[:, 5]), directions(ball)
        if any(e[x] != slot[x] for x in ("color", "layout", "holdout", "balls_cm")):
            wrong.append(f"第 {i + 1} 段和计划不一样")
        if k is None:
            wrong.append(f"第 {i + 1} 段没有看到合拢")
            continue
        d, way = fingertip(s[k])[0] - ball, e.get("way_down") or {}
        off = float(np.linalg.norm(ball - np.array(slot["balls_cm"][e["color"]])))
        print(f"{i + 1:2d}  {NAMES[e['color']]} {e['area']:6s} {len(s) / 30:4.0f}  {way.get('lift_cm')}  {way.get('beside_when_low_cm')}"
              f"  {d @ out:+.1f}  {d @ side:+.1f}  {'；'.join(e['notes'])}{'  [留出]' if e['holdout'] else ''}")  # fmt: skip
        if off > 2:
            wrong.append(f"第 {i + 1} 段的球离计划的位置 {off:.1f} cm")
        if any("盒子里" in n for n in e["notes"]):
            wrong.append(f"第 {i + 1} 段：{'；'.join(e['notes'])}")
    print("要看一下：" + "；".join(wrong) if wrong else "检查通过")
    return len(wrong)


if __name__ == "__main__":
    sys.exit(bool(main(int(sys.argv[1]) if len(sys.argv) > 1 else None)))
