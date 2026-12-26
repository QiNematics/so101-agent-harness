"""lerobot-train：以前的 145 段、上次补录的 40 段，再加近处的 30 段。选项和 lerobot-train 一样。

和 act_marked_v2 只差素材。一帧新素材（上次补录的和这次的）被抽到的次数和 v2 里一样多，
所以新素材的总份额从 1/3 升高，旧素材在 10 万步里被看到的次数相应变少。
"""

import copy
import logging

from near_common import NEAR_ID, NEAR_ROOT, episodes  # noqa: I001  先加好路径

import lerobot.scripts.lerobot_train as train
import numpy as np
from both import DATA, Both, MarkedExtra, Mixed, build
from marked_dataset import MarkedDataset, mark_item

NEAR = episodes()
original_datasets, original_loaders = train.make_train_eval_datasets, train.make_dataloaders


class MarkedNear(MarkedExtra):
    @staticmethod
    def _mark(item):
        return mark_item(item, tuple(NEAR[int(item["episode_index"])]["ring_px"]))


class Three(Both):
    """old 是 v2 的整个训练集，new 是近处的素材。"""

    def pools(self):
        old, extra = self.old.pools()
        table = self.new.hf_dataset.with_format("numpy")
        episode, frame = np.asarray(table["episode_index"]), np.asarray(table["frame_index"])
        first = np.array([NEAR[int(e)]["first"] for e in episode])
        return old, extra, len(self.old) + np.flatnonzero(frame >= first)


def datasets(cfg):
    before = build(cfg, original_datasets)
    near = copy.deepcopy(cfg)
    near.dataset.repo_id, near.dataset.root = NEAR_ID, str(NEAR_ROOT)
    near.dataset.exclude_episodes = [i for i, e in NEAR.items() if e["holdout"]]
    part, held_out = original_datasets(near)
    if held_out is not None or not issubclass(MarkedNear, MarkedDataset):
        raise ValueError("use the fixed hold-out, not eval_split")
    part.__class__ = MarkedNear
    return Three(before, part), None


def share(old: int, extra: int, near: int) -> float:
    """新素材的总份额，使每一帧新素材被抽到的次数和 v2 一样。"""
    new = DATA["new_share"] / (1 - DATA["new_share"]) * old * (extra + near) / extra
    return new / (old + new)


def loaders(cfg, dataset, *args, **kwargs):
    old, extra, near = dataset.pools()

    def sampler(*_args, seed=0, **_kwargs):
        mixed = Mixed(old, np.concatenate([extra, near]), share(len(old), len(extra), len(near)), seed)
        logging.info("frames: %d old, %d extra, %d near; drawn per pass %d", len(old), len(extra), len(near), len(mixed))
        return mixed

    lerobot_sampler, train.EpisodeAwareSampler = train.EpisodeAwareSampler, sampler
    try:
        return original_loaders(cfg, dataset, *args, **kwargs)
    finally:
        train.EpisodeAwareSampler = lerobot_sampler


if __name__ == "__main__":
    train.make_train_eval_datasets, train.make_dataloaders = datasets, loaders
    train.main()
