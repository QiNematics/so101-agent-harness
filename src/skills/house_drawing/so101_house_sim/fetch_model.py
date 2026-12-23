#!/usr/bin/env python3
"""Download the official SO-101 meshes that the simulation needs (16 MB).

The files come from a fixed commit of TheRobotStudio/SO-ARM100 (Apache 2.0,
see model/LICENSE-SO-ARM100). Every file is checked against its SHA-256 before
it is saved. Files that are already present and correct are not downloaded.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

COMMIT = "5f6d2b876a53a4872e405b991dd925556c9e38a4"
URL = f"https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/{COMMIT}/Simulation/SO101/assets/"
MODEL = Path(__file__).resolve().parent / "model"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    (MODEL / "assets").mkdir(exist_ok=True)
    for line in (MODEL / "meshes.sha256").read_text().splitlines():
        expected, name = line.split()
        path = MODEL / "assets" / name
        if path.exists() and digest(path.read_bytes()) == expected:
            continue
        print("Downloading", name)
        with urllib.request.urlopen(URL + name, timeout=60) as response:
            data = response.read()
        if digest(data) != expected:
            sys.exit(f"{name}: checksum mismatch, not saved")
        path.write_bytes(data)
    print("All meshes are in place.")


if __name__ == "__main__":
    main()
