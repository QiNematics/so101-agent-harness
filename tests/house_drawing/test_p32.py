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


def test_correction_off_is_the_old_controller_and_on_is_better():
    """corr=0 的指令和原来的控制器逐拍相同；corr=0.75 走完全程、每拍变化不超限、误差更小。"""

    def run(corr):
        a = Arm()
        log, _, err = dr.execute(a, KIN, Q0, *PLAN, HOUSE, CTRL, 32, OLD, corr=corr)
        assert err is None and a.p[-1] == 16
        d = [i for i, r in enumerate(log) if r[1] in ("pen", "draw")]
        return (
            log,
            d,
            np.sqrt(np.mean([np.sum((KIN.pose(log[i][4])[0] - log[i][5]) ** 2) for i in d])),
        )

    log, d, e0 = run(0.0)
    c = dr.CartesianController(KIN, CTRL, log[d[0] - 1][3])
    path = list(dr.cartesian_path(HOUSE, CTRL.dt))
    for i, (p, v, _) in zip(d, path):
        assert np.allclose(c.step(log[i - 1][4], p, v, dr.R_DES), log[i][3], atol=1e-9)
    log, d, e1 = run(0.75)
    T = np.array([r[3] for r in log])
    assert (
        np.abs(np.diff(T[d], axis=0)).max() <= dr.SLEW + 1e-9
        and np.abs(np.diff(T, axis=0)).max() < 0.02
        and e1 < e0
    )


@pytest.mark.parametrize("fault,kind", [("shake", ShakeStop), ("crash", KeyboardInterrupt)])
def test_correction_keeps_the_safety_stops(fault, kind):
    a = Arm(fault)
    _, _, err = dr.execute(a, KIN, Q0, *PLAN, HOUSE, CTRL, 32, OLD, corr=0.75)
    assert isinstance(err, kind) and a.held == 1 and a.p[-1] == 16


def test_shaking_in_the_test_motion_stops_before_drawing():
    """修正开着时，发抖在小幅试动里就会停。"""
    a = Arm()
    r = a.read

    def shaky():
        q = r()
        if a.p and a.n > 450:
            q[1] += 5 * RAD * np.sin(2 * np.pi * 9 * a.n * 0.02)
        return q

    a.read = shaky
    log, _, err = dr.execute(a, KIN, Q0, *PLAN, HOUSE, CTRL, 32, OLD, corr=0.75)
    assert isinstance(err, ShakeStop) and log[-1][1] in ("raise", "test") and a.p[-1] == 16


class RestArm:
    """只用来测自动关扭矩的规则。"""

    mid = np.zeros(5)

    def __init__(self, off=0, p=16):
        self.q, self.p, self.on = (
            (dr.auto_release.__globals__["REST"] + np.eye(5)[2] * off) * RAD,
            p,
            1,
        )

    def gains(self):
        return {i: [self.p, 0, 32, 1] for i in IDS}

    def _median(self):
        return self.q

    def torque_flags(self):
        return [self.on] * 5 + [0]

    def release(self):
        self.on = 0


@pytest.mark.parametrize(
    "off,p,err,released",
    [
        (0, 16, None, True),
        (8, 16, None, True),
        (20, 16, None, False),
        (0, 32, None, False),
        (0, 16, RuntimeError(), False),
        (0, 16, KeyboardInterrupt(), False),
        (np.nan, 16, None, False),
    ],
)
def test_torque_only_released_in_rest_pose_after_normal_end(off, p, err, released):
    a = RestArm(off, p)
    assert dr.auto_release(a, err) == released and a.on == (not released)


@pytest.mark.parametrize(
    "args,place,corr,shown",
    [
        ([], "near", 0.75, "比例修正 0.75"),
        (["--place", "standard", "--corr", "0"], "standard", 0, "原来的控制器"),
    ],
)
def test_defaults_and_old_settings(args, place, corr, shown, monkeypatch, capsys):
    """新设置是默认；旧设置可以用选项换回来；开始时会显示。"""

    class Seen(Exception):
        pass

    def stop(*a, **k):
        raise Seen

    monkeypatch.setattr(dr, "RealArm", stop)
    monkeypatch.setattr(dr.sys, "argv", ["draw_real.py", "--p", "32", *args])
    with pytest.raises(Seen):
        dr.main()
    out = capsys.readouterr().out
    dr.set_tilt(45)
    assert f"位置：{place}，x = {dr.PLACES[place][0]}" in out and shown in out and "不会动" in out
