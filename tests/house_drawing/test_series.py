"""连续测试的程序：在带静摩擦的仿真手臂上跑完整系列，以及中途停下的各种情况。不连接手臂。"""

import numpy as np, pytest
import series as S, draw_real as dr
from delay_measure import FakeArm, friction
from arm import IDS, RAD
from release import REST
from geometry import Geometry
import sys

sys.path.insert(0, str(S.H / "algo"))
GEO = Geometry(0.0)
OFF = dr.load_fit()["offset"]
import json
from zero_models import NEW

CAL = [*json.loads((NEW / "follower.json").read_text()).values()]


class Arm(FakeArm):
    """加上扭矩开关、寄存器和休息姿势；关扭矩后手臂撑住不动。"""

    def __init__(s, seed=0, fault=None):
        lim = np.array([[c["range_min"], c["range_max"]] for c in CAL], float)
        s.mid = lim[:5].mean(1) - OFF / RAD
        s.limits = (lim[:5] - s.mid[:, None]) * RAD
        s.grip_limits = lim[5]
        super().__init__((REST - s.mid) * RAD, friction(), 0.009, seed=seed)
        s.on, s.cap, s.fault, s.runs, s.bad, s.peak_current, s.closed = (
            0,
            0,
            fault,
            0,
            np.zeros((5, 3)),
            np.zeros(5),
            False,
        )
        s.temp = 27

    def gripper_ticks(s):
        return 1521

    def torque_flags(s):
        return [s.on] * 5 + [0]

    def gains(s):
        return {i: [16 * s.g, 0, 32, 1] for i in IDS}

    def _median(s):
        return np.rint(s.d.d.qpos[s.d.a] / RAD) * RAD

    def _r1(s, i, a):
        return s.temp

    def _r2(s, i, a):
        return s.cap

    def enable(s):
        s.on, s.cap = 1, 521
        s.runs += 1
        s.last_target = s._median()
        s.queue.clear()
        s.goal = s.last_target / RAD
        s.d.d.ctrl[s.d.u] = s.last_target
        return s.read()

    def release(s):
        s.on, s.cap = 0, 0

    def read(s):
        q = super().read()
        if s.runs == 3 and s.on:
            if s.fault == "shake" and s.g == 2:
                q[2] += 5 * RAD * np.sin(2 * np.pi * 9 * s.t)
            if s.fault == "crash" and s.g == 2 and s.t % 1 < 0.02:
                raise KeyboardInterrupt
            if s.fault == "current":
                s.peak_current[1] = 1.2
        return q


def go(tmp, fault=None, stop=lambda: False, order=S.ORDER, monkeypatch=None):
    a = Arm(fault=fault)
    monkeypatch.setattr(S, "logfile", lambda t: tmp / f"{t}.npz")
    monkeypatch.setattr(dr, "LOGS", tmp, raising=False)
    try:
        return a, *S.series(a, GEO, "s", view=False, stop=stop, sleep=lambda s: None, order=order)
    finally:
        dr.set_tilt(45)


def test_full_series(tmp_path, monkeypatch):
    a, done, why = go(tmp_path, monkeypatch=monkeypatch)
    assert (
        why is None
        and len(done) == 10
        and all(d["ok"] and d["torque_off"] for d in done)
        and "".join(d["method"] for d in done) == "旧新新旧新旧新旧旧新"
        and a.g == 1
        and not a.on
        and a.cap == 0
    )
    assert (
        len(list(tmp_path.glob("s_*.npz"))) == 10
        and len(json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))["passes"]) == 10
    )
    import sim

    monkeypatch.setattr(sim, "LOGS", tmp_path, raising=False)
    E = {m: [] for m in "旧新"}
    for d in done:
        L = np.load(tmp_path / f"{d['tag']}.npz")
        s = L["phase"] == "draw"
        k = dr.Kinematics(0.0)
        E[d["method"]].append(
            np.sqrt(
                np.mean(
                    [np.sum((k.pose(q)[0] - p) ** 2) for q, p in zip(L["q_meas"][s], L["p_des"][s])]
                )
            )
            * 1e3
        )
    print({m: np.round(v, 2).tolist() for m, v in E.items()})
    assert np.mean(E["新"]) < np.mean(E["旧"])


@pytest.mark.parametrize("fault,held", [("shake", True), ("crash", True), ("current", False)])
def test_fault_in_third_pass_stops_series(fault, held, tmp_path, monkeypatch):
    a, done, why = go(tmp_path, fault, monkeypatch=monkeypatch)
    assert (
        len(done) == 3 and not done[-1]["ok"] and why and a.runs == 3 and a.g == 1 and a.on == held
    )


def test_resume_after_stop(tmp_path, monkeypatch):
    n = [0]

    def stop():
        n[0] += 1
        return n[0] == 9 * (S.PAUSE + 1) + 3  # 第 10 遍的倒计时里停下

    a, done, why = go(tmp_path, stop=stop, monkeypatch=monkeypatch)
    assert why and len(done) == 9
    b = Arm()
    done, why = S.series(
        b, GEO, "s", view=False, stop=lambda: False, sleep=lambda s: None, first=10
    )
    dr.set_tilt(45)
    assert (
        why is None
        and b.runs == 1
        and [d["n"] for d in done] == list(range(1, 11))
        and done[-1]["method"] == "新"
    )
    with pytest.raises(RuntimeError):
        S.series(Arm(), GEO, "s", view=False, first=5)


def test_q_between_passes(tmp_path, monkeypatch):
    n = [0]

    def stop():
        n[0] += 1
        return n[0] > S.PAUSE + 5  # 第二遍的倒计时里按 Q

    a, done, why = go(tmp_path, stop=stop, monkeypatch=monkeypatch)
    assert why == "按了空格键" and len(done) == 1 and a.runs == 1 and not a.on


@pytest.mark.parametrize("change", ["pose", "hot", "torque", "gain"])
def test_not_ready_never_starts(change, tmp_path, monkeypatch):
    a = Arm()
    if change == "pose":
        a.d.d.qpos[a.d.a[1]] += 20 * RAD
    if change == "hot":
        a.temp = 60
    if change == "torque":
        a.on = 1
    if change == "gain":
        a.g = 2
    monkeypatch.setattr(dr, "LOGS", tmp_path, raising=False)
    done, why = S.series(a, GEO, "s", view=False, stop=lambda: False, sleep=lambda s: None)
    assert why and not done and a.runs == 0
    dr.set_tilt(45)
