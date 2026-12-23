"""悬空画房子。默认只做规划检查和仿真；加 --go 才会开扭矩、动真机。"""

import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from arm import IDS, RAD, RealArm
from paths import LOGS, record
from live_view import Sender
from shake import ShakeDetector, ShakeStop
from geometry import Geometry, gripper_angle
from so101_house.controller import (
    CartesianController,
    ControlConfig,
    ReadingFilter,
    SafetyStop,
    solve_ik,
)
from so101_house.draw_house import Q_SEED
from so101_house.kinematics import ARM_JOINTS, Kinematics
from so101_house.sim_arm import SimArm
from so101_house.trajectory import HouseConfig, cartesian_path, house_points, joint_path
from release import auto_release
from zero_fit import load_fit

HERE = LOGS
TILT = R_DES = None


def set_tilt(deg):
    """夹爪从竖直向下往前倾的角度。"""
    global TILT, R_DES
    TILT = np.radians(deg)
    s, c = np.sin(TILT), np.cos(TILT)
    R_DES = np.array([[s, 0, c], [0, 1, 0], [-c, 0, s]])


MAX_CORR, SLEW = (
    0.05,
    0.012,
)  # 比例修正最多 [rad]；用比例修正时，目标每拍最多变这么多 [rad]（arm.write 超过 0.02 会拒绝）
PLACES = {"standard": (0.22, 45), "near": (0.17, 20)}  # 名字：(房子底边 x [m], 夹爪前倾角 [度])
set_tilt(45)


class SoftSim(SimArm):
    """用真机的起始姿态和桌面高度；刚度调低，模拟 P=16 时的重力下垂。"""

    def __init__(self, pen, q, dt, table_z, kp):
        super().__init__(pen, q, dt)
        self.model.geom("floor").pos[2] = table_z
        self.model.actuator_gainprm[:, 0], self.model.actuator_biasprm[:, 1] = kp, -kp
        self.last_target = np.array(q)
        self.current = np.zeros(5)
        self.kp0 = kp

    def set_p(self, values):
        k = self.kp0 * values[1] / 16
        self.model.actuator_gainprm[:, 0], self.model.actuator_biasprm[:, 1] = k, -k

    def write(self, q):
        self.last_target = np.array(q)
        super().write(q)

    def enable(self):
        return self.read()

    def hold(self):
        pass


def plan(kin, geo, q0, grip, house, ctrl, table_z):
    """整条关节路径 + 间隙检查。返回 (抬起姿态, 起点上方姿态, 画线时的关节参考)。"""
    seed = Q_SEED + [0, 0, 0, -TILT, 0]
    q_above = solve_ik(kin, house_points(house)[0] + [0, 0, house.lift], R_DES, seed, ctrl)
    sigma, margin = np.inf, np.inf

    def low(q):
        z = geo.lowest(q, grip)[2]
        return min(z, geo.pen_z()) - table_z, z - table_z

    q_up = None
    for dl in np.arange(0.2, 0.9, 0.05):
        q = q0 - [0, dl, 0, 0, 0]
        if low(q)[0] > 0.08 and q[1] > kin.limits[1, 0] + 0.1:
            q_up = q
            break
    if q_up is None:
        raise SafetyStop("从当前姿态抬不起来，请换一个起始姿势")
    base = geo.set(q0, grip) or geo.contacts()
    raise_z = [low(q)[1] for q in np.linspace(q0, q_up, 40)]
    if np.min(np.diff(raise_z)) < -0.0005:
        raise SafetyStop("抬起过程中有部件会先往下走")
    move = [low(q)[0] for q in np.linspace(q_up, q_above, 80) if not (geo.contacts() - base)]
    if len(move) < 80 or min(move) < 0.03:
        raise SafetyStop("去起点的路上间隙不够或会自碰")
    refs, q, clear = [], q_above, []
    for i, (p, _, _) in enumerate(cartesian_path(house, ctrl.dt)):
        q = solve_ik(kin, p, R_DES, q, ctrl)
        refs.append(q)
        sigma = min(sigma, np.linalg.svd(kin.reduced_jacobian(q), compute_uv=False)[-1])
        margin = min(margin, np.min(np.minimum(q - kin.limits[:, 0], kin.limits[:, 1] - q)))
        if i % 10 == 0:
            clear.append(low(q)[0])
            if geo.contacts() - base:
                raise SafetyStop("画线时会自碰")
    print(
        f"规划通过：奇异值 {sigma:.3f}，离限位 {np.degrees(margin):.1f} 度，"
        f"移动时离桌面至少 {min(move) * 1000:.0f} mm，画线时至少 {min(clear) * 1000:.0f} mm"
    )
    if sigma < 0.02:
        raise SafetyStop("太靠近奇异位形")
    if min(clear) < 0.05:
        raise SafetyStop("悬空高度不足 50 mm")
    return q_up, q_above, refs


def run(
    arm,
    kin,
    q0,
    q_up,
    q_above,
    refs,
    house,
    ctrl,
    p_new=None,
    log=None,
    view=None,
    corr=0.0,
    middle=None,
):
    """corr：关节比例修正，0 = 原来的控制器。修正只看当前误差，不累积。middle：不画房子，在起点上方改做这件事。"""
    read = ReadingFilter(ctrl)
    log = [] if log is None else log
    shake = ShakeDetector()
    q_start = read.start(arm.read)
    if np.max(np.abs(q_start - q0)) > 0.03:
        raise SafetyStop("手臂在规划之后被动过")

    def step(target, phase, ref, p_des=None):
        arm.write(target)
        q = read(arm.read())
        log.append(
            (
                time.perf_counter(),
                phase,
                np.array(ref),
                np.array(target),
                q,
                np.full(3, np.nan) if p_des is None else p_des,
                arm.current.copy(),
            )
        )
        if view:
            view.send(phase, q, p_des)  # 不等待；窗口出问题也不影响这里
        shake(q, arm.current)
        return q

    def correct(cmd, ref, q, last):
        """比例修正 + 每拍限幅；结果照样经过 step 里的限位、突跳检查和发抖检测。"""
        if not corr:
            return cmd
        cmd = cmd + np.clip(corr * (ref - q), -MAX_CORR, MAX_CORR)
        return last + np.clip(cmd - last, -SLEW, SLEW)

    def follow(a, b, offset, phase):
        for q in joint_path(a, b, ctrl.max_joint_speed, ctrl.dt):
            m = step(q + offset, phase, q)
            if np.max(np.abs(q - m)) > ctrl.max_lead:
                raise SafetyStop("关节跟不上目标")
        return settle(b, offset, phase)

    def settle(goal, offset, phase):
        """慢慢补偿重力下垂，直到实际角度到位。补偿量最多 0.2 rad。"""
        m = read.last
        for i in range(int(6 / ctrl.dt)):
            e = goal - m
            if i > 25 and np.max(np.abs(e)) < 0.012:
                return offset
            offset = np.clip(offset + 1.5 * ctrl.dt * np.clip(e, -0.1, 0.1), -0.2, 0.2)
            m = step(goal + offset, phase, goal)
        raise SafetyStop(f"到位误差太大：{np.degrees(goal - m).round(1)} 度")

    if p_new:  # 手臂撑在桌面上时再改 P，然后原地观察 1 秒
        for _ in range(25):
            step(q0, "rest", q0)
        arm.set_p({i: p_new for i in IDS})
        for _ in range(50):
            step(q0, "rest", q0)
    off = follow(q0, q_up, np.zeros(5), "raise")
    if p_new:  # 小幅试动：每个关节 ±2°，比例修正也开着，发抖会先在这里出现
        m, last = read.last, q_up + off
        for k in range(5):
            for i in range(1, 101):
                qr = q_up + np.eye(5)[k] * np.radians(2) * np.sin(2 * np.pi * i / 100) * np.sin(
                    np.pi * i / 100
                )
                last = correct(qr + off, qr, m, last)
                m = step(last, "test", qr)
        for _ in range(50):
            last = correct(q_up + off, q_up, m, last)
            m = step(last, "test", q_up)
        print("小幅试动通过，没有发抖", flush=True)
    off = follow(q_up, q_above, off, "move")
    c = CartesianController(kin, ctrl, q_above + off)
    q, last = read.last, q_above + off
    if middle:
        middle(last, log, shake)
        refs, path = [q_above], []
    else:
        path = cartesian_path(house, ctrl.dt)
    for ref, (p, v, drawing) in zip(refs, path):
        cmd = c.step(q, p, v, R_DES)
        if corr:
            cmd = np.clip(correct(cmd, ref, q, last), c.lo, c.hi)
        q = step(cmd, "draw" if drawing else "pen", ref, p)
        last = cmd
    off = np.clip(last - refs[-1], -0.2, 0.2)
    off = (
        follow(refs[-1], q_up, off, "back") if np.max(np.abs(last - refs[-1] - off)) < 1e-6 else off
    )
    # 放回原来撑住桌面的姿势；补偿量逐渐归零，避免用力压桌面
    n = 0
    path = list(joint_path(q_up, q0, ctrl.max_joint_speed / 2, ctrl.dt))
    for n, qr in enumerate(path, 1):
        m = step(qr + off * (1 - n / len(path)), "lower", qr)
        if np.max(np.abs(qr - m)) > ctrl.max_lead:
            raise SafetyStop("放下时跟不上目标")
    for _ in range(50):
        step(q0, "lower", q0)
    return log, read.rejected


def report(log, kin, tag):
    d = [r for r in log if r[1] == "draw"]
    qe = np.degrees(np.array([r[4] - r[2] for r in d]))
    tip = np.array([kin.pose(r[4])[0] for r in d])
    e = tip - np.array([r[5] for r in d])
    n = np.linalg.norm(e, axis=1) * 1000
    print(
        f"[{tag}] 笔尖误差（编码器推算）：平均 {n.mean():.2f}，RMS {np.sqrt((n**2).mean()):.2f}，最大 {n.max():.2f} mm"
    )
    for k, j in enumerate(ARM_JOINTS):
        print(f"   {j:14s} 平均 {np.abs(qe[:, k]).mean():.2f}°  最大 {np.abs(qe[:, k]).max():.2f}°")
    np.savez(
        HERE / f"{tag}.npz",
        t=[r[0] for r in log],
        phase=[r[1] for r in log],
        q_ref=[r[2] for r in log],
        q_cmd=[r[3] for r in log],
        q_meas=[r[4] for r in log],
        p_des=[r[5] for r in log],
        current=[r[6] for r in log],
    )


def execute(
    arm, kin, q0, q_up, q_above, refs, house, ctrl, p_new, p_old, view=None, corr=0.0, middle=None
):
    """开扭矩并执行。无论正常结束、发抖还是出错，都会停住、保持扭矩、把 P 改回去。

    返回 (日志, 丢弃读数, 异常)。
    """
    log, rej, err = [], 0, None
    try:
        arm.enable()
        _, rej = run(arm, kin, q0, q_up, q_above, refs, house, ctrl, p_new, log, view, corr, middle)
    except BaseException as e:
        err = e
    steps = ([arm.hold] if err and arm.last_target is not None else []) + (
        [lambda: arm.set_p(p_old)] * 2 if p_new else []
    )
    for f in steps:  # 每一步都要做，互不影响
        try:
            f()
        except BaseException as e:
            err = err or e
    if view:
        view.send("stopped" if err else "done", np.zeros(5))
    return log, rej, err


def sim_job(job):
    kp, pen, q0, q_up, q_above, refs, house, ctrl, limits, table_z, p_new, tilt, corr = job
    set_tilt(tilt)
    kin = Kinematics(pen)
    kin.limits = limits
    s = SoftSim(pen, q0, ctrl.dt, table_z, kp)
    log, _ = run(s, kin, q0, q_up, q_above, refs, house, ctrl, p_new, corr=corr)
    return kp, log


def worst_clearance(log, geo, grip, off, cands, table_z):
    """零位偏差有几种解释；对每一种都算整条路径上夹爪离桌面的最小距离。"""
    q = np.array([r[4] for r in log if r[1] not in ("rest", "raise", "lower")])[::25]
    out = {}
    for n, (o, tilt, h) in cands.items():
        p = np.array([geo.lowest(x - off + o, grip) for x in q])
        out[n] = float((p[:, 2] + p[:, 0] * tilt).min() + h - table_z)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--p", type=int, choices=[24, 32], help="临时 P 增益；不填就不改")
    ap.add_argument("--view", action="store_true", help="打开实时轨迹窗口")
    ap.add_argument("--tag", help="记录的名字")
    ap.add_argument("--hover", type=float, default=0.08, help="夹爪尖离桌面 [m]")
    ap.add_argument(
        "--place",
        choices=PLACES,
        default="near",
        help="房子位置：near = 靠近底座（默认）；standard = 前三次的位置",
    )
    ap.add_argument(
        "--corr",
        type=float,
        default=0.75,
        help="关节比例修正，0 到 0.75；默认 0.75（只在 near、P=32 时重复测试过）；0 = 原来的控制器",
    )
    ap.add_argument("--x", type=float, help="房子底边 x [m]，不填就用 --place 的值")
    ap.add_argument("--tilt", type=float, help="夹爪前倾角 [度]，不填就用 --place 的值")
    a = ap.parse_args()
    if not 0 <= a.corr <= 0.75:
        ap.error("--corr 只能在 0 到 0.75 之间，再大在仿真里会来回摆动")
    a.x = a.x if a.x is not None else PLACES[a.place][0]
    a.tilt = a.tilt if a.tilt is not None else PLACES[a.place][1]
    print(
        "=" * 60
        + f"\n本次设置\n  控制器：{f'比例修正 {a.corr}' if a.corr else '原来的控制器（不加修正）'}\n  位置：{a.place}，x = {a.x} m，前倾 {a.tilt}°，高度 {a.hover} m\n  P：{f'画的时候 {a.p}，结束后恢复 16' if a.p else '不改（16）'}\n  {'会开扭矩，手臂会动。全程人和宠物都不要进入手臂的活动范围，随时能断电' if a.go else '只检查，手臂不会动'}\n  旧设置：--place standard --corr 0\n"
        + "=" * 60,
        flush=True,
    )
    set_tilt(a.tilt)
    f = load_fit()
    off, table = f["offset"], f["table_z"]
    print(
        "零位修正（度）：",
        np.degrees(off).round(2),
        " 桌面点残差 mm：",
        f["resid"].round(1),
        " 留一预测误差 mm：",
        f["loo"].round(1),
        " 旧 5 点 mm：",
        f["old5"].round(1),
    )
    if (
        f["match"].lower() != "y"
        or np.abs(f["resid"]).max() > 3
        or np.abs(f["loo"]).max() > 4
        or not f["spread_ok"]
    ):
        sys.exit("手动核对没有通过，不动真机。")
    ctrl = ControlConfig(max_joint_speed=0.25)
    house = HouseConfig(origin_x=a.x, z_paper=table + a.hover, lift=0.02)
    kin, geo = Kinematics(0.0), Geometry(0.0)
    arm = RealArm(dt=ctrl.dt, offset=off)
    if any(arm.torque_flags()):
        sys.exit("有舵机扭矩已经开着，先不动。")
    q0, grip = arm._median(), gripper_angle(arm.gripper_ticks(), arm.grip_limits, geo.m)
    kin.limits = np.column_stack(
        [
            np.maximum(kin.limits[:, 0], arm.limits[:, 0]),
            np.minimum(kin.limits[:, 1], arm.limits[:, 1]),
        ]
    )
    print(
        "当前姿态（度，已修正）：",
        np.degrees(q0).round(1),
        " 夹爪最低点离桌面 mm：",
        round((geo.lowest(q0, grip)[2] - table) * 1000, 1),
    )
    q_up, q_above, refs = plan(kin, geo, q0, grip, house, ctrl, table)
    floor = min(table, geo.lowest(q0, grip)[2]) - 0.001
    with ProcessPoolExecutor(3) as ex:
        for kp, log in ex.map(
            sim_job,
            [
                (
                    kp,
                    0.0,
                    q0,
                    q_up,
                    q_above,
                    refs,
                    house,
                    ctrl,
                    kin.limits,
                    floor,
                    a.p,
                    a.tilt,
                    a.corr,
                )
                for kp in (6, 12, 40)
            ],
        ):
            report(log, kin, f"sim_kp{kp}")
            w = worst_clearance(log, geo, grip, off, f["candidates"], table)
            print(
                "   时长 %.0f s，各种零位解释下的最小间隙 mm：" % (len(log) * ctrl.dt),
                {k: round(v * 1000) for k, v in w.items()},
            )
            if min(w.values()) < 0.05:
                raise SafetyStop("某种零位解释下间隙不足 50 mm")
    if not a.go:
        arm.close()
        return
    view = None
    if a.view:
        view = Sender(
            np.array([p for p, _, dr in cartesian_path(house, ctrl.dt) if dr]), a.tag or "real"
        )
        print("实时窗口：", "已打开" if view.wait_ready() else "没有打开，继续画图", flush=True)
    if np.max(np.abs(arm._median() - q0)) > 0.02:
        sys.exit("手臂在规划期间被动过，没有开扭矩。")
    gains, tag = arm.gains(), a.tag or (f"real_p{a.p}" if a.p else "real_again")
    if record(f"{tag}.npz").exists():
        sys.exit(f"{tag}.npz 已经存在，请用 --tag 换个名字，没有开扭矩。")
    p_old = {i: g[0] for i, g in gains.items()}
    print("原来的增益 [P, I, D, 锁定]：", gains)
    if a.p:
        if set(p_old.values()) != {16} or any(g[3] != 1 for g in gains.values()):
            sys.exit("P 不是 16，或舵机没有锁定，没有开扭矩。")
        (HERE / "gains_backup.json").write_text(json.dumps(gains), encoding="utf-8")
    log, rej, err = execute(
        arm, kin, q0, q_up, q_above, refs, house, ctrl, a.p, p_old, view, a.corr
    )
    if any(r[1] == "draw" for r in log):
        report(log, kin, tag)
    elif log:
        np.savez(
            HERE / f"{tag}.npz",
            phase=[r[1] for r in log],
            q_cmd=[r[3] for r in log],
            q_meas=[r[4] for r in log],
            current=[r[6] for r in log],
        )
    print("结果：", "正常完成，已放回原姿势" if err is None else f"已停止，保持位置：{err!r}")
    print(f"丢弃读数 {rej}，超时周期 {arm.overruns}，峰值电流 A {arm.peak_current.round(2)}")
    print("现在的增益：", arm.gains(), " 扭矩状态：", arm.torque_flags())
    auto_release(arm, err)
    arm.close()
    if err is not None:
        sys.exit(2)


if __name__ == "__main__":
    main()
