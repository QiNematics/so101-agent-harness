import numpy as np
import pytest

from run_sim import Q_START
from so101_house.controller import ControlConfig, ReadingFilter, SafetyStop, rotation_error
from so101_house.draw_house import draw_house, preflight
from so101_house.kinematics import Kinematics
from so101_house.sim_arm import SimArm
from so101_house.trajectory import HouseConfig, cartesian_path

KIN = Kinematics(0.03)


def run(house=None, arm_kw=None, **ctrl):
    cfg = ControlConfig(**ctrl)
    arm = SimArm(0.03, Q_START, cfg.dt, **(arm_kw or {}))
    err, low, targets = [], [], []
    write = arm.write
    arm.write = lambda q: (targets.append(q.copy()), write(q))

    def on_step(phase, p_des, drawing):
        if drawing:
            err.append(np.linalg.norm(arm.true_tip() - p_des) * 1000)
        elif phase == "move":
            low.append(arm.true_tip()[2])

    rejected = draw_house(arm, KIN, house or HouseConfig(), cfg, on_step)
    return arm, np.array(err), min(low), np.array(targets), rejected, cfg


def test_jacobian_matches_finite_difference():
    rng = np.random.default_rng(1)
    for _ in range(20):
        q, dq = rng.uniform(-1, 1, 5), rng.normal(size=5) * 1e-6
        p0, R0 = KIN.pose(q - dq / 2)
        p1, R1 = KIN.pose(q + dq / 2)
        num = np.concatenate([p1 - p0, KIN.task_axes(q) @ rotation_error(R0, R1)])
        assert np.allclose(KIN.reduced_jacobian(q) @ dq, num, atol=1e-10)


def test_feedforward_is_derivative_of_path():
    path = list(cartesian_path(HouseConfig(), 0.02))
    p, v = np.array([s[0] for s in path]), np.array([s[1] for s in path])
    assert np.allclose((p[2:] - p[:-2]) / 0.04, v[1:-1], atol=2e-3)


def test_draws_house_within_limits():
    arm, err, low, targets, _, cfg = run()
    assert err.max() < 1.0
    assert low > 0.01  # 移动途中笔不碰桌面
    assert not arm.contacts
    assert np.all(targets >= KIN.limits[:, 0]) and np.all(targets <= KIN.limits[:, 1])
    assert np.max(np.abs(np.diff(targets, axis=0))) <= cfg.max_joint_speed * cfg.dt + 1e-9


def test_half_torque_still_works():
    _, err, *_ = run(arm_kw={"torque_scale": 0.5})
    assert err.max() < 1.0


@pytest.mark.parametrize("seed", range(3))
def test_isolated_glitches_are_ignored(seed):
    _, err, _, _, rejected, _ = run(arm_kw={"glitch_rate": 0.01, "seed": seed})
    assert rejected > 5 and err.max() < 1.0


def test_persistent_bad_readings_stop():
    f = ReadingFilter(ControlConfig())
    f.start(lambda: np.zeros(5))
    for _ in range(4):
        assert np.all(f(np.full(5, np.nan)) == 0)
    with pytest.raises(SafetyStop):
        f(np.full(5, 1.0))


def test_glitch_or_nan_in_first_readings():
    for bad in (1.2, np.nan):
        seq = iter([np.full(5, bad), *[np.zeros(5)] * 4])
        assert np.all(ReadingFilter(ControlConfig()).start(lambda: next(seq)) == 0)


def test_weak_arm_stops_instead_of_dragging_on():
    with pytest.raises(SafetyStop):
        run(arm_kw={"torque_scale": 0.05})


def test_unreachable_house_is_refused_before_moving():
    with pytest.raises(SafetyStop):
        preflight(KIN, HouseConfig(origin_x=0.30), ControlConfig())


def test_collision_detection_is_active():
    arm = SimArm(0.03, np.array([0, 0.6, 0.6, 1.2, 0]), 0.02)
    arm.write(np.array([0, 0.6, 0.6, 1.2, 0]))
    assert arm.contacts
