"""用没有参与调参的录制（第 73 到 144 段）检查 perception.balls。只读数据集，不碰相机和机械臂。

    python scripts/evaluation/eval_ball_vision.py ~/three_balls/data/so101_three_balls

标注在 ball_vision_labels.csv：每段取首帧、末帧，再随机取两帧中间画面；标注时没有看程序的判断。
只标目标球；另外两个球在整段里都留在垫子上。
held 是夹在空中，ambiguous 是人也分不清，两者的正确答案都是 unknown，但只有 held 计入统计。
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import cv2
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from agent.results import Color  # noqa: E402
from perception.balls import analyse  # noqa: E402

KEY = "videos/observation.images.front/"


def judge(job: tuple[Path, dict, list[dict]]) -> list[tuple[dict, dict[str, str]]]:
    root, episode, rows = job
    cv2.setNumThreads(1)
    name = f"chunk-{episode[KEY + 'chunk_index']:03d}/file-{episode[KEY + 'file_index']:03d}.mp4"
    out = []
    with av.open(str(root / "videos/observation.images.front" / name)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        for row in rows:
            when = episode[KEY + "from_timestamp"] + int(row["frame"]) / 30
            video.seek(int(when / stream.time_base), stream=stream)
            frame = next(f for f in video.decode(stream) if f.time >= when - 1 / 60)
            scene = analyse(frame.to_ndarray(format="bgr24")).scene
            out.append((row, {c.value: p.value for c, p in scene.items()}))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    root = parser.parse_args().dataset.expanduser()
    labels = defaultdict(list)
    with open(Path(__file__).with_name("ball_vision_labels.csv")) as file:
        for row in csv.DictReader(file):
            labels[int(row["episode"])].append(row)
    columns = ["episode_index", *(KEY + k for k in ("chunk_index", "file_index", "from_timestamp"))]
    episodes = [
        e
        for f in sorted((root / "meta/episodes").rglob("*.parquet"))
        for e in pq.read_table(f, columns=columns).to_pylist()
    ]
    jobs = [(root, e, labels[e["episode_index"]]) for e in episodes if e["episode_index"] in labels]
    counts, wrong = Counter(), []
    with ProcessPoolExecutor(6) as pool:
        for row, scene in (x for part in pool.map(judge, jobs) for x in part):
            for color in Color:
                truth = row["target_place"] if color.value == row["target"] else "on_mat"
                said = scene[color.value]
                counts[row["kind"], truth, said] += 1
                if truth != "ambiguous" and said not in (truth, "unknown"):
                    wrong.append((row["episode"], row["frame"], color.value, truth, said))
    for kind in ("rest", "moving"):
        print("手臂在起始位置" if kind == "rest" else "手臂在动")
        for truth in ("on_mat", "in_box", "held", "ambiguous"):
            line = {s: counts[kind, truth, s] for s in ("on_mat", "in_box", "unknown")}
            if sum(line.values()):
                print(f"  实际 {truth:9s} -> " + "  ".join(f"{k} {v}" for k, v in line.items()))
    print("判断错误（不含 unknown）：", len(wrong))
    for item in wrong:
        print("  ", *item)


if __name__ == "__main__":
    main()
