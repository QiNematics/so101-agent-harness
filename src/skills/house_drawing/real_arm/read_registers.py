"""只读：打印六个舵机的标定、限位、当前位置等寄存器。不写任何东西。"""

import statistics, sys
import scservo_sdk as s
from paths import follower_port

REG = dict(
    model=(3, 2),
    mode=(33, 1),
    homing=(31, 2),
    min_pos=(9, 2),
    max_pos=(11, 2),
    max_torque=(16, 2),
    P=(21, 1),
    D=(22, 1),
    I=(23, 1),
    torque_on=(40, 1),
    accel=(41, 1),
    goal_pos=(42, 2),
    goal_time=(44, 2),
    goal_vel=(46, 2),
    torque_lim=(48, 2),
    lock=(55, 1),
    pos=(56, 2),
    volt=(62, 1),
    temp=(63, 1),
    status=(65, 1),
)
port = s.PortHandler(sys.argv[1] if len(sys.argv) > 1 else follower_port())
assert port.openPort() and port.setBaudRate(1_000_000)
ph = s.PacketHandler(0)


def rd(i, a, n):
    for _ in range(5):
        v, r, e = (ph.read1ByteTxRx if n == 1 else ph.read2ByteTxRx)(port, i, a)
        if r == 0:
            return v
    return None


try:
    rows = {}
    for i in range(1, 7):
        d = {}
        for k, (a, n) in REG.items():
            vs = [v for v in (rd(i, a, n) for _ in range(7)) if v is not None]
            d[k] = statistics.median_low(vs) if vs else None
        h = d["homing"]
        if h is not None:
            d["homing"] = -(h & 0x7FF) if h & 0x800 else h
        rows[i] = d
    print("reg".ljust(11), *(f"id{i}".rjust(7) for i in rows))
    for k in REG:
        print(k.ljust(11), *(str(rows[i][k]).rjust(7) for i in rows))
finally:
    port.closePort()
