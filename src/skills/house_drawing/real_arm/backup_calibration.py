"""只读：把六个舵机 EEPROM 区（0-39）、55、80-86 号寄存器和 LeRobot 用到的 RAM 值存成带日期的备份。"""

import json, sys, time
from pathlib import Path
import scservo_sdk as s
from paths import follower_port

NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
out = Path(sys.argv[1])
p = s.PortHandler(follower_port())
assert p.openPort() and p.setBaudRate(1_000_000)
h = s.PacketHandler(0)


def rd(i, a):
    v = []
    while len(v) < 3:
        x, r, _ = h.read1ByteTxRx(p, i, a)
        if r == 0:
            v.append(x)
    return sorted(v)[1]


def dump():
    return {
        n: {str(a): rd(i, a) for a in [*range(0, 40), 40, 41, 48, 49, 55, *range(80, 87)]}
        for i, n in enumerate(NAMES, 1)
    }


d, e = dump(), dump()
same = d == e
w = lambda r, a: r[str(a)] | r[str(a + 1)] << 8
cal = {}
for i, n in enumerate(NAMES, 1):
    r = d[n]
    o = w(r, 31)
    o = -(o & 0x7FF) if o & 0x800 else o
    cal[n] = dict(id=i, drive_mode=0, homing_offset=o, range_min=w(r, 9), range_max=w(r, 11))
out.mkdir(exist_ok=True)
(out / "registers.json").write_text(
    json.dumps(dict(time=time.strftime("%F %T"), registers=d), indent=1)
)
(out / "follower_old.json").write_text(json.dumps(cal, indent=4))
assert json.loads((out / "registers.json").read_text())["registers"] == dump()
print(
    "two dumps equal:",
    same,
    "| file equals servos: True | torque",
    [d[n]["40"] for n in NAMES],
    "lock",
    [d[n]["55"] for n in NAMES],
)
print(json.dumps(cal))
p.closePort()
