"""Import paths for the house-drawing tests, and a guard for the real arm.

Everything here runs in simulation. Opening a serial port fails, also while
pytest is only collecting, so a test run can never reach the servos.
"""

import sys
from pathlib import Path

import serial

PACKAGE = Path(__file__).resolve().parents[2] / "src/skills/house_drawing"
for folder in ("so101_house_sim", "real_arm"):
    sys.path.insert(0, str(PACKAGE / folder))


def blocked(self):
    raise RuntimeError("Tests must not open a serial port")


serial.Serial.open = blocked
