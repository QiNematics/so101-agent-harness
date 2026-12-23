#!/usr/bin/env bash
# ACT training on the pink-ball dataset (local only, nothing is uploaded).
set -eo pipefail
source "$HOME/three_balls/env.sh"
export PATH="$HOME/miniforge3/envs/lerobot071/bin:$PATH" PYTHONUNBUFFERED=1

lerobot-train --dataset.repo_id=$DATASET --dataset.root=$DATA_ROOT --policy.type=act --policy.device=cuda --policy.push_to_hub=false --trackio.push_to_hub=false --batch_size=8 --steps=50000 --save_freq=10000 --output_dir=$HOME/three_balls/train/act_pink --job_name=act_pink
