"""record_near.py，但两只手臂是模拟的，画面来自录像。不打开串口、相机和窗口。假的手臂用的是上次补录的测试。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = Path.home() / "projects/so101-agent-harness-three-balls/scripts/three_balls/extra/tests"
sys.path[:0] = [str(OLD), str(ROOT / "scripts/recording/near")]
import sim_extra  # noqa: E402, F401  先换掉手臂、相机和窗口
import record_near  # noqa: E402

if __name__ == "__main__":
    record_near.main()
