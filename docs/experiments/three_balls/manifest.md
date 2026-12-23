# Three-ball files: what is in Git and what is not

All paths starting with `~/three_balls` are on the Ubuntu workstation. State: 23 December 2026, about 22:20.

## In Git

| Path | Content |
|---|---|
| [`scripts/three_balls/`](../../../scripts/three_balls/) | Copies of the scripts in `~/three_balls`, same folder layout |
| [`results/`](results/) | Text output of the checks behind the reported numbers |
| [`dataset_145.sha256`](dataset_145.sha256) | Checksums of the 58 dataset files, relative to the dataset folder |
| [`models.sha256`](models.sha256) | Checksums of the last ACT and SmolVLA inference folders, relative to `~/three_balls/train` |

The scripts are byte-for-byte copies except `env.sh`, where the two serial device names are replaced by variables. Set `FOLLOWER_PORT` and `LEADER_PORT` as in [`configs/robot.env.example`](../../../configs/robot.env.example) before loading it. The camera paths belong to this workstation. `extra.txt` was produced again from the saved predictions when this record was made.

The training and check scripts expect the folder `~/three_balls`. On a new machine, copy the contents of `scripts/three_balls` there. `check_box_clearance/fk.py`, which is also used by some later `geo.py` and `over.py` checks, additionally reads the SO-101 meshes from `~/projects/so101-house-drawing-source-2026-12-23/`, which is not in Git; the branch `feat/house-drawing` can fetch the same official meshes. `check_crash_1905/arms.py`, `check_crash_1905/soak.py`, `check_before_rollout/now_arm*.py` and `compare_arms.py` open the servo ports. They only read.

## Not in Git

| Path | Content | Size |
|---|---|---:|
| `~/three_balls/data/so101_three_balls` | Dataset, 145 episodes, 163,726 frames | 2.9 GB |
| `~/three_balls/data/so101_three_balls_trial1` | First trial, 5 episodes, not used | 83 MB |
| `~/three_balls/backup/so101_three_balls_145` | Verified copy of the dataset | 2.9 GB |
| `~/three_balls/backup/` (others) | Older copies with 50, 73, 97 and 121 episodes | 7.4 GB |
| `~/three_balls/train/act_pink` | ACT, checkpoints at 10000 to 50000 steps | 2.9 GB |
| `~/three_balls/train/smolvla_mix16k` | SmolVLA, checkpoints at 4000 to 16000 steps | 5.0 GB |
| `~/three_balls/train/smolvla_smoke` | 100-step test | 1.3 GB |
| `~/three_balls/train/*.log` | Full training logs | 3.3 MB |
| `~/three_balls/check_*` | Images, `.npz` files and the long `joints.txt` and `load.txt` | not measured |

For inference alone, `checkpoints/050000/pretrained_model` of ACT is 207 MB and `checkpoints/016000/pretrained_model` of SmolVLA is 910 MB.

**The dataset, its copies and the models are all on the same physical disk.** A disk failure would lose all of them.

## Check the files

```bash
(cd ~/three_balls/data/so101_three_balls && sha256sum -c --quiet ~/three_balls/backup/so101_three_balls_145.sha256) && echo OK
```

The dataset files change when more episodes are recorded. The checksums then only fit the backup copy.

## Software

Python 3.12.16, LeRobot 0.7.1, PyTorch 2.15.0, torchvision 0.29.2, transformers 5.22.2, accelerate 1.16.0, NumPy 2.5.5, OpenCV 4.14.0.94, Rerun 0.45.0, NVIDIA driver 580.196.07, Ubuntu 22.04.5. Conda environment: `lerobot071`.

Base models: `lerobot/smolvla_base` at `5e8d12a6e297`, `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` at `4cde9d208e19`.

Arm calibration (SHA-256, start): follower `45c28afd38bb`, leader `7f3f925eb517`. The follower calibration is the one made on 23 December, described in the house drawing record on `feat/house-drawing`.
