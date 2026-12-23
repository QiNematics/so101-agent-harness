"""测延迟的程序：在带静摩擦的仿真里找回已知的延迟；流程正常结束、出错时停住。不连接手臂。"""

import numpy as np, pytest
import delay_measure as dt, draw_real as dr
from test_p32 import KIN, Q0, CTRL, F, GEO, GRIP


def setup():
    x, t = dr.PLACES["near"]
    dr.set_tilt(t)
    h = dr.HouseConfig(origin_x=x, z_paper=F["table_z"] + 0.08, lift=0.02)
    return h, dr.plan(KIN, GEO, Q0, GRIP, h, CTRL, F["table_z"])


@pytest.mark.parametrize("delay", [0.005, 0.02, 0.04])
def test_known_delay(delay):
    try:
        h, pl = setup()
        a, D = dt.FakeArm(Q0, dt.friction(), delay, seed=3), []
        log, _, err = dr.execute(
            a, KIN, Q0, *pl, h, CTRL, 32, {i: 16 for i in dt.IDS}, middle=dt.measure(a, a, D)
        )
        assert err is None and a.p[-1] == 16
        O = dt.summary(D)
        print(delay)
        dt.show(O)
        for n, o in O.items():
            assert abs(o["load"][0] - delay * 1e3) < 4, n
        for n, o in O.items():
            assert abs(o["run_delay"][0] - delay * 1e3) < 3 and o["load_r2"] > 0.8, n
    finally:
        dr.set_tilt(45)


def test_far_from_center_stops():
    try:
        h, pl = setup()
        a = dt.FakeArm(Q0, dt.friction(), 0.02)
        D = []
        p = a.poll
        a.poll = lambda k: (lambda r: (r[0] + (90 if a.t > 0 and len(D) > 20 else 0), *r[1:]))(p(k))
        _, _, err = dr.execute(
            a, KIN, Q0, *pl, h, CTRL, 32, {i: 16 for i in dt.IDS}, middle=dt.measure(a, a, D)
        )
        assert isinstance(err, dr.SafetyStop) and a.p[-1] == 16
    finally:
        dr.set_tilt(45)
