"""P=32 流程的测试，全部在仿真里，不连接手臂。"""

import numpy as np, pytest
from paths import record
import draw_real as dr
from arm import IDS, RAD
from zero_fit import load_fit
from geometry import Geometry
from shake import ShakeStop

L = np.load(record("run1_p16.npz"))
F = load_fit()
CTRL = dr.ControlConfig(max_joint_speed=0.25)
HOUSE = dr.HouseConfig(origin_x=0.22, z_paper=F["table_z"] + 0.08, lift=0.02)
KIN, GEO = dr.Kinematics(0.0), Geometry(0.0)
Q0 = L["q_ref"][0]
GRIP = -0.17
PLAN = dr.plan(KIN, GEO, Q0, GRIP, HOUSE, CTRL, F["table_z"])
OLD = {i: 16 for i in IDS}


class Arm(dr.SoftSim):
    def __init__(self, fault=None):
        super().__init__(0.0, Q0, CTRL.dt, F["table_z"] - 0.003, 6)
        self.fault, self.n, self.p, self.held = fault, 0, [], 0

    def set_p(self, v):
        self.p.append(v[1])
        super().set_p(v)

    def hold(self):
        self.held += 1

    def read(self):
        self.n += 1
        q = super().read()
        if self.p and self.p[-1] == 32:
            if self.fault == "shake" and self.n > 300:
                q[2] += 5 * RAD * np.sin(2 * np.pi * 9 * self.n * 0.02)
            if self.fault == "crash" and self.n > 300:
                raise KeyboardInterrupt
            if self.fault == "current":
                self.current = np.array([0, 0, 0.4 * (self.n // 2 % 2), 0, 0])
        return q


def go(fault=None):
    a = Arm(fault)
    return a, *dr.execute(a, KIN, Q0, *PLAN, HOUSE, CTRL, 32, OLD)


def test_normal_run_restores_p():
    a, log, _, err = go()
    assert err is None and a.p[0] == 32 and a.p[-1] == 16 and a.held == 0
    assert [p for p in dict.fromkeys(r[1] for r in log)][:4] == ["rest", "raise", "test", "move"]


@pytest.mark.parametrize(
    "fault,kind", [("shake", ShakeStop), ("current", ShakeStop), ("crash", KeyboardInterrupt)]
)
def test_faults_hold_and_restore(fault, kind):
    a, _, _, err = go(fault)
    assert isinstance(err, kind) and a.held == 1 and a.p[-1] == 16
