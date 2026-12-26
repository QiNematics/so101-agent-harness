"""留出的近处 6 段：旧模型和新模型合拢时手伸到哪里。用显卡或 DEVICE=cpu，不碰手臂。

用法：evaluate_near.py 旧检查点 新检查点   （都是 pretrained_model 文件夹）
画面取合拢前 60、45、30、20、10 帧，和 v2 的离线测试一样。每段取中位数。
“往远处”是模型合拢的位置比 Qi 在同一段里合拢的位置多伸出多少。两边都用手臂的命令算，不经过前方相机，
所以相机稍微动过也不影响。没有预测合拢的画面另外数。
这 6 段不参加训练，也不用来选检查点。只有 6 段，只能看方向，不能证明有用。
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from near_common import NEAR_ID, NEAR_ROOT, episodes, states  # noqa: I001

from common import RESULTS, closing
from evaluate import predict
from lerobot.datasets import LeRobotDataset
from make_cases import BEFORE_CLOSING, FRONT, WRIST, picture
from pose import RECORDED, to_table
from record_extra import directions, fingertip


def cases() -> tuple[dict, list]:
    data, tracks, table = LeRobotDataset(NEAR_ID, root=NEAR_ROOT, return_uint8=True), states(), episodes()
    found = {k: [] for k in ("front", "wrist", "state", "ring")}
    rows = []
    for i, e in table.items():
        if not e["holdout"]:
            continue
        start, close = int(data.meta.episodes["dataset_from_index"][i]), closing(tracks[i][:, 5])
        hand = fingertip(np.asarray(data.hf_dataset.with_format("numpy")[start + close]["action"], float))[0]
        for back in BEFORE_CLOSING:
            item = data[start + close - back]
            for name, key in (("front", FRONT), ("wrist", WRIST)):
                found[name].append(cv2.cvtColor(picture(item, key), cv2.COLOR_RGB2GRAY))
            found["state"].append(tracks[i][close - back].astype(np.float32))
            found["ring"].append(e["ring_px"])
            rows.append((i, e, to_table(RECORDED, [e["ring_px"]])[0], hand))
    return {k: np.array(v) for k, v in found.items()}, rows


def main(old: Path, new: Path) -> None:
    pictures, rows = cases()
    results = {}
    for label, model in (("旧模型", old), ("新模型", new)):
        P, per = predict(model, pictures), {}
        for n, (i, _, ball, hand) in enumerate(rows):
            k = closing(P[n, :, 5])
            out, side = directions(ball)
            d = None if k is None else fingertip(P[n, k])[0] - hand
            per.setdefault(i, []).append(None if d is None else (float(d @ out), float(d @ side), float(np.linalg.norm(d))))
        results[label] = {
            str(i): [None] * 3 + [0] if not (ok := [x for x in v if x]) else [*np.median(ok, axis=0).round(2).tolist(), len(ok)]
            for i, v in per.items()
        }
    kinds = {i: e for i, e, _, _ in rows}
    print("段  球     范围        旧：往远处  往盒子  相差  合拢/5 | 新：往远处  往盒子  相差  合拢/5")
    for i, e in kinds.items():
        cells = [" ".join("   -" if x is None else f"{x:+5.2f}" for x in r[str(i)][:3]) + f"  {r[str(i)][3]}" for r in results.values()]
        print(f"{i + 1:2d}  {e['color']:5s}  {e['area']:6s} {cells[0]} | {cells[1]}")
    for label, r in results.items():
        ok = np.array([v[:3] for v in r.values() if v[3]], float)
        if len(ok):
            m = np.median(ok, axis=0)
            print(f"{label}：中位数往远处 {m[0]:+.2f}，往盒子 {m[1]:+.2f}，相差 {m[2]:.2f} cm（{len(ok)} 段）")
    (RESULTS / "near.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3])) if len(sys.argv) > 2 else sys.exit(__doc__)
