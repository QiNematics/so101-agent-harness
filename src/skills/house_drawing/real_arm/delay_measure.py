"""测每个关节从收到目标到动起来的延迟。默认只检查和仿真；加 --go 才会开扭矩、动真机。
在原来位置的房子起点上方（悬空，离限位比新位置远），一次只动一个关节，幅度约 2°：阶跃（分开通信、舵机反应、静摩擦）和慢速斜坡（运动中的滞后）。"""

import argparse, json, sys, time
from pathlib import Path
import numpy as np, mujoco
import draw_real as dr
from paths import record
from arm import IDS, RAD, RealArm
from so101_house.controller import SafetyStop

N, H, P_NEW = ["pan", "lift", "elbow", "wrist", "roll"], Path(__file__).parent, 32
STEPS, REPS, SPAN = (
    (8, 16, 24),
    3,
    22,
)  # 阶跃大小（刻度，约 0.7/1.4/2.1°）、每种重复次数、斜坡从 -22 到 +22 刻度
V1, V2, FAR = (
    45.0,
    120.0,
    45,
)  # 斜坡的慢速、快速（刻度/秒，约 4 和 10.5 度/秒）；离中心超过 45 刻度（4°）就停


class Bus:
    """真机：只轮询一个舵机，约 0.4 ms 一次。"""

    def __init__(s, arm):
        s.a = arm

    def now(s):
        return time.perf_counter()

    def send(s, q):
        s.a._send(q)
        s.a.last_target = np.array(q)

    def poll(s, k):
        d, c, _ = s.a.ph.readTxRx(s.a.port, IDS[k], 56, 15)
        if c != 0 or len(d) < 15:
            return None
        w = lambda i: d[i] | d[i + 1] << 8
        sg = lambda v, b: -(v & (1 << b) - 1) if v >> b & 1 else v
        return (
            w(0) - s.a.mid[k],
            sg(w(2), 15),
            sg(w(4), 10),
            sg(w(13), 15),
            w(11) - s.a.mid[k],
        )  # 位置 速度 负载 电流 舵机收到的目标

    def resume(s):
        s.a.next_tick = s.now()


def sequence(rng):
    """一个关节的动作：[(类型, 参数, [(时刻, 相对中心的刻度)...], 时长)]。"""
    S = [("step", s * d) for s in STEPS for d in (1, -1) for _ in range(REPS)]
    R = [("ramp", (d, f)) for d in (1, -1) for f in (0, 1) for _ in range(2)]
    out = []
    for i in rng.permutation(len(S)):
        s = S[i][1]
        out += [
            ("step", s, [(0, s)], rng.uniform(0.33, 0.42)),
            ("step", -s, [(0, 0)], rng.uniform(0.33, 0.42)),
        ]
    for i in rng.permutation(len(R)):
        d, fast_first = R[i][1]
        va, vb = (V2, V1) if fast_first else (V1, V2)
        ta, tb = SPAN / va, SPAN / vb
        pre = [(j * 0.02, -d * SPAN * min(1, (j + 1) / 15)) for j in range(15)]
        n = int(np.ceil((ta + tb) / 0.02))
        out.append(("pre", 0, pre, 0.6))
        x = lambda t: -d * SPAN + d * (va * min(t, ta) + vb * np.clip(t - ta, 0, tb))
        out.append(
            (
                "ramp",
                (d, va, vb),
                [(j * 0.02, x((j + 1) * 0.02)) for j in range(n)],
                n * 0.02 + 0.25,
            )
        )
        out.append(
            ("pre", 0, [(j * 0.02, d * SPAN * (1 - min(1, (j + 1) / 15))) for j in range(15)], 0.5)
        )
    return out


def measure(arm, bus, data, seed=0):
    def middle(base, log, shake):
        rng = np.random.default_rng(seed)
        for k in range(5):
            for kind, par, sched, dur in sequence(np.random.default_rng(seed * 10 + k)):
                q = arm.read()  # 其余关节也查一遍健康
                if np.isfinite(q).all():
                    log.append(
                        (
                            time.perf_counter(),
                            "delay",
                            base,
                            arm.last_target,
                            q,
                            np.full(3, np.nan),
                            arm.current.copy(),
                        )
                    )
                start = arm.last_target[k] / RAD
                t0 = bus.now()
                i, rows, sends, miss = 0, [], [], 0
                nxt = t0
                c = q[k] / RAD if np.isfinite(q).all() else None
                while (t := bus.now()) - t0 < dur + 0.06:  # 先看 60 ms 再发目标
                    if i < len(sched) and t - t0 >= 0.06 + sched[i][0]:
                        g = base.copy()
                        g[k] += sched[i][1] * RAD
                        bus.send(g)
                        sends.append((bus.now(), g[k] / RAD))
                        i += 1
                    r = bus.poll(k)
                    if r is None:
                        miss += 1
                        if miss > 20:
                            raise SafetyStop(f"{IDS[k]} 号连续读不到")
                        continue
                    miss = 0
                    t = bus.now()
                    rows.append((t, *r))
                    if abs(r[0] - base[k] / RAD) > FAR + 25:
                        raise SafetyStop(f"{IDS[k]} 号离中心太远")  # 25 刻度：重力下垂
                    if t >= nxt:
                        nxt = t + 0.02
                        qq = np.where(np.arange(5) == k, r[0] * RAD, base)
                        shake(qq, np.where(np.arange(5) == k, abs(r[3]) * 6.5e-3, 0))
                data.append(
                    dict(
                        joint=k,
                        kind=kind,
                        par=par,
                        rows=np.array(rows),
                        sends=np.array(sends),
                        start=start,
                    )
                )
            print(f"  {N[k]} 测完", flush=True)
        bus.resume()

    return middle


# ---------- 分析 ----------
def first(mask, n):
    """连续 n 个样本都满足的第一个位置。"""
    r = np.convolve(mask, np.ones(n), "valid") if len(mask) >= n else []
    i = np.flatnonzero(np.asarray(r) >= n - 0.5)
    return int(i[0]) if len(i) else None


def step_times(d):
    """毫秒：舵机内部目标开始走的时刻、负载开始变、位置动 2 刻度；动的那一刻内部目标领先多少刻度；内部目标的速度。
    舵机收到新目标后，按速度上限（寄存器 46）慢慢把内部目标（寄存器 67）移过去，所以开始时刻用直线外推。负载符号和运动方向相反。"""
    r, t0 = d["rows"], d["sends"][0, 0]
    t = r[:, 0]
    pre = t < t0
    post = np.flatnonzero(t > t0)
    s = np.sign(d["par"])
    ms = lambda i: None if i is None else float((t[post[i]] - t0) * 1e3)
    if pre.sum() < 10:
        return None
    p0, l0 = np.median(r[pre, 1]), np.median(r[pre, 3])
    noise = np.abs(r[pre, 3] - l0).max()
    x = r[post]
    g0 = r[pre, 5][-1]
    size = abs(d["sends"][0, 1] - g0)
    G = (x[:, 5] - g0) * s
    T = (x[:, 0] - t0) * 1e3
    m = (G >= 2) & (G <= size - 3)
    v, st = np.polyfit(T[m], G[m], 1) if m.sum() > 8 and np.ptp(G[m]) > 4 else (np.nan, np.nan)
    mv = first((x[:, 1] - p0) * s >= 2, 3)
    return dict(
        goal=float(-st / v) if v > 0 else None,
        vgoal=float(v * 1e3) if v > 0 else None,
        load=ms(first(np.abs(x[:, 3] - l0) > noise + 5, 2)),
        move=ms(mv),
        lead=None if mv is None else float(G[mv] - (x[mv, 1] - p0) * s),
        dist=float((x[-1, 1] - p0) * s),
    )


def load_delay(ds, D=np.arange(0, 80, 0.5)):
    """运动中的延迟：负载 = a*(目标(t-延迟) - 位置) + b + c*速度。这个关系不含摩擦，所以卡住、滑动都能用。返回 ms、a、拟合优度。"""
    best = (9e9,)
    A = []
    for d in ds:
        r, S = d["rows"], d["sends"]
        t = r[:, 0]
        v = np.interp(t - 0.004, t, r[:, 1]) - np.interp(t + 0.004, t, r[:, 1])
        A.append((t, r[:, 1], v, r[:, 3], S, d["start"]))
    y = np.concatenate([a[3] for a in A])
    sst = ((y - y.mean()) ** 2).sum()
    for x in D:
        e = np.concatenate(
            [
                np.r_[a[5], a[4][:, 1]][np.searchsorted(a[4][:, 0] + x * 1e-3, a[0], "right")]
                - a[1]
                for a in A
            ]
        )
        X = np.column_stack([e, np.concatenate([a[2] for a in A]), np.ones(len(e))])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        s = ((y - X @ b) ** 2).sum()
        if s < best[0]:
            best = (s, x, b[0])
    return best[1], best[2], 1 - best[0] / sst


def ramp_lead(d):
    """斜坡慢段、快段里目标平均领先多少刻度（各段后 60%），以及由两段差得到的总滞后 ms。"""
    r, S = d["rows"], d["sends"]
    s, va, vb = d["par"]
    ta = SPAN / va
    T0 = S[0, 0]
    t = r[:, 0] - T0
    g = np.interp(r[:, 0], S[:, 0] + 0.02, S[:, 1])
    e = (g - r[:, 1]) * s
    m = lambda a, b: float(e[(t > a + 0.4 * (b - a)) & (t < b)].mean())
    x, y = m(0, ta), m(ta, ta + SPAN / vb)
    return ((x, y) if va < vb else (y, x)) + ((y - x) / (vb - va) * 1e3,)


def summary(data):
    O = {}
    q = lambda v: (
        (float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75)), len(v))
        if len(v)
        else (np.nan,) * 3 + (0,)
    )
    for k in sorted({d["joint"] for d in data}):
        st = [
            (abs(d["par"]), step_times(d)) for d in data if d["joint"] == k and d["kind"] == "step"
        ]
        st = [(s, x) for s, x in st if x]
        f = lambda key, s=None: q([x[key] for z, x in st if x[key] is not None and s in (None, z)])
        rp = [d for d in data if d["joint"] == k and d["kind"] == "ramp"]
        ld = [load_delay(rp[i::4]) for i in range(4)]
        al = load_delay(rp)
        le = [ramp_lead(d) for d in rp]
        R = np.concatenate([d["rows"] for d in data if d["joint"] == k])
        dt = np.diff(R[:, 0])
        upd = lambda c: float(np.median(np.diff(R[np.flatnonzero(np.diff(R[:, c]) != 0), 0]))) * 1e3
        O[N[k]] = dict(
            goal=f("goal"),
            load=f("load"),
            vgoal=f("vgoal"),
            lead=f("lead"),
            move={s: f("move", s) for s in STEPS},
            moved={s: f("dist", s)[0] for s in STEPS},
            nomove={s: sum(x["move"] is None for z, x in st if z == s) for s in STEPS},
            run_delay=q([x[0] for x in ld]),
            load_gain=al[1],
            load_r2=al[2],
            lead_slow=q([x[0] for x in le]),
            lead_fast=q([x[1] for x in le]),
            lag=q([x[2] for x in le]),
            poll=float(np.median(dt[dt < 0.05])) * 1e3,
            upd_load=upd(3),
            upd_pos=upd(1),
        )
    return O


def show(O):
    f = lambda v: f"{v[0]:5.1f} [{v[1]:.0f}-{v[2]:.0f}]"
    for n, o in O.items():
        print(
            f"{n:6s} 内部目标开始 {f(o['goal'])} n={o['goal'][3]}（速度 {o['vgoal'][0]:.0f} 刻度/秒） 负载开始变 {f(o['load'])} n={o['load'][3]} | 开始移动",
            " ".join(
                f"{s}刻度:{f(v)}(没动 {o['nomove'][s]}/{v[3] + o['nomove'][s]})"
                for s, v in o["move"].items()
            ),
            f"动时领先 {f(o['lead'])} 刻度\n       运动中延迟 {f(o['run_delay'])} (R² {o['load_r2']:.2f}，每刻度负载 {abs(o['load_gain']):.1f}) 斜坡领先刻度 慢 {f(o['lead_slow'])} 快 {f(o['lead_fast'])} 速度差算出的滞后 {f(o['lag'])} | 轮询 {o['poll']:.2f} ms",
        )


# ---------- 仿真手臂 ----------
class FakeArm:
    """带静摩擦和已知延迟的手臂，自己的时钟；接口同 RealArm + Bus。"""

    def __init__(s, q0, T, delay, age=0.0, seed=0):
        sys.path.insert(0, str(H / "algo"))
        from plant import Dyn

        s.rng = np.random.default_rng(seed)
        s.d = Dyn(np.asarray(q0) / RAD, T, np.ones(5), 1, s.rng, 0.2)
        s.d.m.opt.timestep = 0.0005
        s.T, s.delay, s.age = T, delay, age
        s.t, s.goal, s.queue, s.hist, s.last_target, s.current, s.g, s.p = (
            0.0,
            np.asarray(q0) / RAD,
            [],
            [],
            np.array(q0),
            np.zeros(5),
            1,
            [],
        )
        s.overruns = 0
        s.d.d.ctrl[s.d.u] = q0

    def adv(s, dt):
        for _ in range(max(1, round(dt / 0.0005))):
            while s.queue and s.queue[0][0] <= s.t:
                s.d.d.ctrl[s.d.u] = s.queue.pop(0)[1] * RAD
            D = s.d
            w = np.abs(D.d.qvel[D.a])
            st = w < 2e-3
            new = st & ~D.was
            D.was = st
            if new.any():
                D.th = np.where(
                    new, np.maximum(D.fs * np.exp(D.jit * s.rng.standard_normal(5)), D.fc), D.th
                )
            D.m.dof_frictionloss[D.a] = D.fc + (D.th - D.fc) * np.exp(-((w / D.vs) ** 2))
            mujoco.mj_step(D.m, D.d)
            s.t += 0.0005
            s.hist.append(np.r_[D.d.qpos[D.a] / RAD, s.g * (D.d.ctrl[D.u] - D.d.qpos[D.a]) / RAD])
            s.hist = s.hist[-200:]

    def state(s):
        return s.hist[-1 - min(len(s.hist) - 1, round(s.age / 0.0005))]

    def now(s):
        return s.t

    def send(s, q):
        g = np.rint(np.asarray(q) / RAD)
        s.goal = g
        s.queue.append((s.t + s.delay, g))
        s.last_target = np.array(q)
        s.adv(0.0005)

    def poll(s, k):
        s.adv(0.0005)
        x = s.state()
        return np.rint(x[k]), 0, np.rint(4 * x[5 + k]), np.rint(abs(x[5 + k]) / 3), s.goal[k]

    def resume(s):
        pass

    def read(s):
        return np.rint(s.state()[:5]) * RAD if s.hist else np.rint(s.d.d.qpos[s.d.a] / RAD) * RAD

    def write(s, q):
        assert np.abs(np.asarray(q) - s.last_target).max() <= 0.02
        s.send(q)
        s.adv(0.0195)

    def set_p(s, v):
        s.p.append(v[1])
        s.g = v[1] / 16
        s.d.m.actuator_gainprm[:, 0] = 5.8 * s.g
        s.d.m.actuator_biasprm[:, 1] = -5.8 * s.g

    def enable(s):
        return s.read()

    def hold(s):
        pass


def friction():
    F = json.loads((H / "algo/fit.json").read_text())
    return np.array([F[str(k)][0] for k in range(5)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--tag", default="delay_1")
    a = ap.parse_args()
    out = getattr(dr, "LOGS", H) / f"{a.tag}.npz"
    x, tilt = dr.PLACES["standard"]
    dr.set_tilt(tilt)
    f = dr.load_fit()
    ctrl = dr.ControlConfig(max_joint_speed=0.25)
    house = dr.HouseConfig(origin_x=x, z_paper=f["table_z"] + 0.08, lift=0.02)
    kin, geo = dr.Kinematics(0.0), dr.Geometry(0.0)
    arm = RealArm(dt=ctrl.dt, offset=f["offset"])
    if any(arm.torque_flags()):
        sys.exit("有舵机扭矩已经开着，先不动。")
    q0, grip = arm._median(), dr.gripper_angle(arm.gripper_ticks(), arm.grip_limits, geo.m)
    kin.limits = np.column_stack(
        [
            np.maximum(kin.limits[:, 0], arm.limits[:, 0]),
            np.minimum(kin.limits[:, 1], arm.limits[:, 1]),
        ]
    )
    q_up, q_above, refs = dr.plan(kin, geo, q0, grip, house, ctrl, f["table_z"])
    base = geo.set(q0, grip) or geo.contacts()
    low, mar = [], []
    for k in range(5):  # 测试时会到的姿势，留到 6°
        for dq in np.radians(np.arange(-6, 6.1, 1)):
            q = q_above + np.eye(5)[k] * dq
            low.append(geo.lowest(q, grip)[2] - f["table_z"])
            mar.append(np.minimum(q - kin.limits[:, 0], kin.limits[:, 1] - q).min())
            if geo.contacts() - base:
                raise SafetyStop("测试姿势会自碰")
    print(
        f"测试姿势（±6°）离桌面至少 {min(low) * 1e3:.0f} mm，离限位至少 {np.degrees(min(mar)):.0f}°"
    )
    if min(low) < 0.05 or min(mar) < np.radians(5):
        raise SafetyStop("测试姿势余量不够")
    fake, D = FakeArm(q0, friction(), 0.02), []
    log, _ = dr.run(
        fake, kin, q0, q_up, q_above, refs, house, ctrl, P_NEW, middle=measure(fake, fake, D)
    )
    w = dr.worst_clearance(log, geo, grip, f["offset"], f["candidates"], f["table_z"])
    print(f"整个过程约 {fake.t:.0f} 秒；各种零位解释下离桌面最少 {min(w.values()) * 1e3:.0f} mm")
    if min(w.values()) < 0.05:
        raise SafetyStop("间隙不足 50 mm")
    if not a.go:
        arm.close()
        return
    if record(out.name).exists():
        sys.exit("这个记录名已经有了，没有开扭矩。")
    if np.max(np.abs(arm._median() - q0)) > 0.02:
        sys.exit("手臂被动过，没有开扭矩。")
    gains = arm.gains()
    p_old = {i: g[0] for i, g in gains.items()}
    if set(p_old.values()) != {16} or any(g[3] != 1 for g in gains.values()):
        sys.exit("P 不是 16，或舵机没有锁定，没有开扭矩。")
    (getattr(dr, "LOGS", H) / "gains_backup.json").write_text(json.dumps(gains), encoding="utf-8")
    D = []
    log, rej, err = dr.execute(
        arm,
        kin,
        q0,
        q_up,
        q_above,
        refs,
        house,
        ctrl,
        P_NEW,
        p_old,
        middle=measure(arm, Bus(arm), D, 1),
    )
    np.savez(out, data=np.array(D, dtype=object), allow_pickle=True)
    print("结果：", "正常完成，已放回原姿势" if err is None else f"已停止，保持位置：{err!r}")
    print(
        "增益：", arm.gains(), "扭矩：", arm.torque_flags(), "峰值电流", arm.peak_current.round(2)
    )
    dr.auto_release(arm, err)
    arm.close()
    if D:
        show(summary(D))


if __name__ == "__main__":
    main()
