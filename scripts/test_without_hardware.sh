#!/usr/bin/env bash
# 在看不到串口、相机和显卡的环境里跑测试。
# bwrap 给测试一个全新的 /dev，里面没有 ttyACM*、video* 和 nvidia*；项目文件只读。
set -euo pipefail
cd "$(dirname "$0")/.."
exec bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --unshare-net --die-with-parent \
  --setenv PYTHONDONTWRITEBYTECODE 1 \
  bash -c '
    if compgen -G "/dev/ttyACM*" || compgen -G "/dev/ttyUSB*" || [ -e /dev/serial ]; then
      echo "还能看到串口，不跑测试"; exit 1
    fi
    exec "$@"' _ "${PYTHON:-$HOME/miniforge3/envs/lerobot071/bin/python}" -m unittest discover -t . -s tests/agent "$@"
