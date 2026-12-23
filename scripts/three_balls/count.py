import os
from collections import Counter
from lerobot.datasets import LeRobotDatasetMetadata
meta = LeRobotDatasetMetadata(os.environ["DATASET"], root=os.environ["DATA_ROOT"])
counts = Counter(task for ep in meta.episodes for task in ep["tasks"])
for task, n in counts.items():
    print(f"{n:4d}  {task}")
print(f"total {meta.total_episodes} episodes, {meta.total_frames} frames")
