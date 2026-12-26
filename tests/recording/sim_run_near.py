"""整个补录程序走一遍：真的 record_near.sh 和 LeRobot，手臂是假的，画面来自录像。数据写进临时文件夹。"""

import json
import os
import shutil
import sys
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

import cv2
import numpy as np

ROOT, THREE = Path(__file__).resolve().parents[2], Path.home() / "three_balls"
OLD = Path.home() / "projects/so101-agent-harness-three-balls/scripts/three_balls/extra/tests"
WORK = Path(tempfile.mkdtemp())
os.environ["WORK"] = str(WORK)
sys.path[:0] = [str(OLD), str(ROOT / "scripts/recording/near")]
import record_near  # noqa: E402
import test_extra as old  # noqa: E402

SLOTS = [
    {"layout": n, "balls_cm": {k: old.place_of(old.EPISODE[c], k).round(2).tolist() for k in old.COLORS}, "color": c, "start": "rest",
     "miss_cm": None, "holdout": False, "area": "右下角"} for n, c in enumerate(("blue", "green"), 1)
]  # fmt: skip


def make_frames() -> None:
    """录像里的几段画面，BGR，和相机给的一样。"""
    import pandas as pd

    (WORK / "frames").mkdir(exist_ok=True)
    root = THREE / "data/so101_three_balls"
    meta = pd.concat(pd.read_parquet(f) for f in sorted(root.glob("meta/episodes/**/*.parquet"))).set_index("episode_index")
    for name in ("front", "wrist"):
        key = f"videos/observation.images.{name}"
        for e in set(old.EPISODE.values()):
            row = meta.loc[e]
            video = cv2.VideoCapture(str(root / key / f"chunk-{row[f'{key}/chunk_index']:03d}/file-{row[f'{key}/file_index']:03d}.mp4"))
            first, n = round(row[f"{key}/from_timestamp"] * 30), int(row["length"])
            pictures = []
            for k in [*range(15), *range(20, n - 6, 12), *range(n - 5, n)]:
                video.set(cv2.CAP_PROP_POS_FRAMES, first + k)
                pictures.append(video.read()[1])
            np.savez(WORK / f"frames/{name}_{e:03d}.npz", im=np.stack(pictures))


class Run(old.Run):
    """上次的测试工具，换成 record_near.sh。"""

    def __init__(self, folder: Path, world: dict, *args: str, **env: str) -> None:
        shell = folder / "extra/tests"  # old.Run 从 HERE.parent.parent 找 record_extra.sh
        shell.mkdir(parents=True, exist_ok=True)
        script = f'#!/usr/bin/env bash\nexec bash "{ROOT}/scripts/recording/near/record_near.sh" "$@"\n'
        (folder / "record_extra.sh").write_text(script)
        (folder / "env.sh").write_text(
            "export FOLLOWER_PORT=/dev/simulated-arm LEADER_PORT=/dev/simulated-leader FOLLOWER_ID=follower LEADER_ID=leader\n"
            + next(line for line in (THREE / "env.sh").read_text().splitlines(True) if line.startswith("export WRIST_CAM"))
            + next(line for line in (THREE / "env.sh").read_text().splitlines(True) if line.startswith("export FRONT_CAM"))
            + next(line for line in (THREE / "env.sh").read_text().splitlines(True) if line.startswith("export CAMERAS"))
        )
        old.HERE = shell
        plan = {"seed": 0, "check_after": 1, "episodes": SLOTS}
        super().__init__(folder, world, *args, plan=plan, ARM_ENV=str(folder / "env.sh"), NEAR_DATA=str(folder / "data"),
                         EXTRA_ENTRY=str(ROOT / "tests/recording/sim_near.py"), NEAR_PLAN=env.pop("NEAR_PLAN_REAL", str(folder / "plan.json")), WORK=str(WORK),
                         HF_DATASETS_CACHE=str(WORK / "cache"), **env)  # fmt: skip

    def way(self, slot: dict, sideways: float) -> None:
        """主臂抬高，到球旁边 sideways 厘米处放低，再到球那里合拢，回来。"""
        self.key("n")
        self.wait("开始录了")
        ball = old.place_of(old.EPISODE[slot["color"]], slot["color"])
        aside = ball - np.array([sideways, 0.0])
        for where, height, grip in ((aside, 9.0, 25), (aside, 0.8, 25), (ball, 0.2, 25), (ball, 0.2, 2), (ball, 9.0, 2)):
            self.world(play=True, leader=[*old.joints_at(where, height)[:5], grip])
            time.sleep(1.2)
        self.world(play=None, end=True, leader=old.REST)
        time.sleep(1)
        self.key("n")
        self.wait("n = 保留")


class Recording(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        make_frames()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(WORK, ignore_errors=True)

    def test_two_episodes(self):
        folder = WORK / "run"
        run = Run(folder, {"episode": old.EPISODE["blue"], "leader": old.REST})
        self.addCleanup(run.close)
        run.begin()
        self.assertIn("这一段的球在：右下角", run.text)
        run.way(SLOTS[0], 3.5)  # 太早放低：提醒，按 r 重录
        self.assertIn("可能先碰到了球", run.text[run.text.rfind("没在录") :])
        run.key("r")
        run.wait("手离开画面，按 n")
        run.scene(SLOTS[0])
        time.sleep(1)
        run.way(SLOTS[0], 0.0)
        self.assertIn("看起来没问题", run.text[run.text.rfind("没在录") :])
        run.key("n")
        run.wait("前 1 段录完了")
        run.finish()
        run = Run(folder, run.state)
        run.wait(r"用：bash scripts/recording/near/record_near.sh checked")
        run.finish()
        run = Run(folder, run.state, "checked")
        self.addCleanup(run.close)
        run.begin()
        run.scene(SLOTS[1])
        time.sleep(1)
        run.way(SLOTS[1], 0.0)
        run.key("n")
        run.wait("已经录了 2/2 段")
        run.finish()
        root = folder / "data" / record_near.NAME
        self.assertEqual(len(record_near.rx.check_saved(root, Path(f"{root}_marks"))), 2)
        note = json.loads((folder / f"data/{record_near.NAME}_marks/episode_001.json").read_text())
        self.assertLess(note["way_down"]["beside_when_low_cm"], 1.0)
        self.assertEqual({p.name for p in (folder / "data").iterdir()}, {record_near.NAME, f"{record_near.NAME}_marks"})

    def test_the_real_plan_starts(self):
        """真的 30 段计划：启动检查通过，走到第一次摆球，再停下。"""
        folder = WORK / "real"
        real = str(ROOT / "scripts/recording/near/plan_near.json")
        run = Run(folder, {"episode": old.EPISODE["pink"], "leader": old.REST}, NEAR_PLAN_REAL=real)
        self.addCleanup(run.close)
        run.begin()
        self.assertIn("第 1/30 段", run.text)
        run.key("q")
        run.wait("已经录了 0/30 段")
        run.finish()

    def test_never_writes_into_an_old_dataset(self):
        with unittest.mock.patch.dict(os.environ, DATA_ROOT=str(THREE / "data/so101_three_balls_extra"), CHECKED="no"):
            with self.assertRaises(SystemExit) as stop:
                record_near.main()
        self.assertIn("新素材只能放进", str(stop.exception))


if __name__ == "__main__":
    unittest.main()
