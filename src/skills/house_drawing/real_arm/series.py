"""新旧控制器各画 5 遍，成对交替。默认只检查；加 --go 才会开扭矩、动真机。每次之间扭矩关闭、手臂撑在休息姿势。
停止：在两遍之间按空格键（画的时候按，画完这遍后停）；这个窗口或实时轨迹窗口都可以。紧急情况直接断电。画的时候按 Ctrl+C 会停在原地并保持扭矩。"""

import argparse, ctypes, json, sys, time
from pathlib import Path
import numpy as np
import draw_real as dr
from arm import IDS, RAD, RealArm
from paths import record
from release import REST, REST_TOL, auto_release
from shake import swings
from so101_house.controller import SafetyStop

H = Path(__file__).resolve().parent
# ---- 以下在画之前就定好，看到数据后不再改 ----
ORDER = "旧新 新旧 新旧 新旧 旧新".split()  # 随机抽取一次（种子 20261223）
CORR, P_NEW, PLACE, PAUSE = {"旧": 0.0, "新": 0.75}, 32, "near", 20
LIMIT = dict(
    rejected=5, overruns=5, temp=45, temp_rise=15, current=1.0, swings=3
)  # 超过任何一项就停下整个测试
PLAN = dict(
    order=ORDER,
    corr=CORR,
    p=P_NEW,
    place=PLACE,
    limits=LIMIT,
    main="每遍到线的距离 RMS（轮廓 RMS）",
    other=["按时间 RMS", "最大误差", "锯齿"],
    method="每对算 新-旧，5 对的平均差和 95% 置信区间（t 分布，自由度 4）",
    rule="主指标的置信区间完全在 0 以下，才算新方法更好",
    excluded="第 4、5 次不参加，因为方案是看了它们才定的；所有完成的遍数都报告",
)


def logfile(tag):
    return dr.LOGS / f"{tag}.npz" if hasattr(dr, "LOGS") else H / f"log_{tag}.npz"


class Stop(Exception):
    pass


def key_pressed():
    import msvcrt

    hit = False
    while msvcrt.kbhit():
        hit |= msvcrt.getwch().lower() in " q\x1b"
    f = dr.LOGS / "live_stop"
    if f.exists():
        f.unlink()
        hit = True
    return hit


def temps(arm):
    return np.array([np.median([arm._r1(i, 63) for _ in range(5)]) for i in IDS])


def ready(arm, t0=None):
    """两遍之间的检查；不合格就抛 Stop。返回温度。"""
    if any(arm.torque_flags()):
        raise Stop("有舵机扭矩开着")
    g = arm.gains()
    if {v[0] for v in g.values()} != {16} or any(v[3] != 1 for v in g.values()):
        raise Stop("P 不是 16，或舵机没有锁定")
    if any(arm._r2(i, 46) for i in IDS):
        raise Stop("速度上限没有恢复")
    d = arm._median() / RAD + arm.mid - REST
    if not np.all(np.abs(d) <= REST_TOL):
        raise Stop(f"手臂不在休息姿势，差 {d.round().tolist()} 刻度")
    t = temps(arm)
    if t.max() > LIMIT["temp"] or t0 is not None and (t - t0).max() > LIMIT["temp_rise"]:
        raise Stop(f"温度太高：{t}")
    return t


def after(arm, log, rej, err):
    """一遍结束后的检查，返回 (统计, 停止原因或 None)。"""
    q, I = np.array([r[4] for r in log]) / RAD, np.array([r[6] for r in log])
    m = lambda A, s: (
        max(swings(A[i : i + 50, k], s) for k in range(5) for i in range(0, max(1, len(A) - 50), 5))
        if len(A) > 3
        else 0
    )
    s = dict(
        rejected=int(rej),
        overruns=int(arm.overruns),
        current=float(arm.peak_current.max()),
        swings=int(max(m(q, 4), m(I, 0.25))),
    )
    bad = [f"{k} = {v}" for k, v in s.items() if v > LIMIT[k]]
    return s, f"没有正常结束：{err!r}" if err is not None else "超过预定范围：" + "，".join(
        bad
    ) if bad else None


def countdown(n, text, stop, sleep=time.sleep):
    for s in range(n, 0, -1):
        print(
            f"\r  >>> {s:2d} 秒后{text}，请不要靠近手臂。按空格键停止测试。   ", end="", flush=True
        )
        sleep(1)
        if stop():
            print()
            raise Stop("按了空格键")
    print(f"\r  >>> 手臂在动，请不要靠近。按空格键：画完这遍就停。{' ' * 30}", flush=True)


def series(
    arm,
    geo,
    name,
    view=True,
    stop=key_pressed,
    sleep=time.sleep,
    order=ORDER,
    pause=PAUSE,
    save=True,
    first=1,
):
    """跑完整个系列；first > 1 时接着以前停下的系列画，顺序和限值不变。返回 (每遍的记录, 停止原因或 None)。"""
    x, tilt = dr.PLACES[PLACE]
    dr.set_tilt(tilt)
    f = dr.load_fit()
    ctrl = dr.ControlConfig(max_joint_speed=0.25)
    house = dr.HouseConfig(origin_x=x, z_paper=f["table_z"] + 0.08, lift=0.02)
    kin = dr.Kinematics(0.0)
    grip = dr.gripper_angle(arm.gripper_ticks(), arm.grip_limits, geo.m)
    kin.limits = np.column_stack(
        [
            np.maximum(kin.limits[:, 0], arm.limits[:, 0]),
            np.minimum(kin.limits[:, 1], arm.limits[:, 1]),
        ]
    )
    todo = [(k + 1, m) for k, pair in enumerate(order) for m in pair]
    done, why, t0, checked, win = [], None, None, None, None
    index = (dr.LOGS if hasattr(dr, "LOGS") else H) / f"{name}.json"
    put = lambda: (
        save
        and index.write_text(
            json.dumps(dict(plan=PLAN, passes=done, stopped=why), ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
    )
    if first == 1 and save and (index.exists() or record(index.name).exists()):
        raise RuntimeError(f"{name} 已经有记录了，请用 --name 换个名字")
    if first > 1:
        old = json.loads(
            (index if index.exists() else record(index.name)).read_text(encoding="utf-8")
        )
        done = old["passes"]
        if len(done) != first - 1 or not all(d["ok"] for d in done) or old["plan"] != PLAN:
            raise RuntimeError("接不上以前的系列")
        done[-1]["stopped_after"] = old["stopped"]
    try:
        for n, (pair, m) in list(enumerate(todo, 1))[first - 1 :]:
            left = (len(todo) - n + 1) * (95 + pause + 8) / 60
            print(
                f"\n===== 第 {n} / {len(todo)} 遍（第 {pair} 对）  {'原来的控制器' if m == '旧' else '比例修正 0.75'}  还剩约 {left:.0f} 分钟 =====",
                flush=True,
            )
            t = ready(arm, t0)
            t0 = t if t0 is None else t0
            q0 = arm._median()
            q_up, q_above, refs = dr.plan(
                kin, geo, q0, grip, house, ctrl, f["table_z"]
            )  # 每遍都从当前姿势重新检查整条路径
            if (
                checked is None or np.abs(q0 - checked).max() > 4 * RAD
            ):  # 姿势变了超过 4 刻度，连仿真也重做
                for corr in CORR.values():
                    log, _ = dr.run(
                        dr.SoftSim(
                            0.0, q0, ctrl.dt, min(f["table_z"], geo.lowest(q0, grip)[2]) - 0.001, 6
                        ),
                        kin,
                        q0,
                        q_up,
                        q_above,
                        refs,
                        house,
                        ctrl,
                        P_NEW,
                        corr=corr,
                    )
                    w = dr.worst_clearance(
                        log, geo, grip, f["offset"], f["candidates"], f["table_z"]
                    )
                    if min(w.values()) < 0.05:
                        raise Stop("间隙不足 50 mm")
                checked = q0
            tag = f"{name}_{n:02d}"
            if save and (logfile(tag).exists() or record(f"{tag}.npz").exists()):
                raise Stop(f"{tag} 已经存在")
            if win and win.proc:
                win.proc.terminate()
            win = (
                dr.Sender(np.array([p for p, _, d in dr.cartesian_path(house, ctrl.dt) if d]), tag)
                if view
                else None
            )
            if win:
                win.wait_ready()
            countdown(pause, "手臂开始动", stop, sleep)
            if np.abs(arm._median() - q0).max() > 4 * RAD:
                raise Stop("倒计时期间手臂被动过")
            arm.overruns, arm.peak_current, arm.bad[:] = 0, np.zeros(5), 0
            start = time.strftime("%H:%M:%S")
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
                {i: 16 for i in IDS},
                win,
                CORR[m],
            )
            if save and log:
                np.savez(
                    logfile(tag),
                    t=[r[0] for r in log],
                    phase=[r[1] for r in log],
                    q_ref=[r[2] for r in log],
                    q_cmd=[r[3] for r in log],
                    q_meas=[r[4] for r in log],
                    p_des=[r[5] for r in log],
                    current=[r[6] for r in log],
                )
            stat, bad = after(arm, log, rej, err)
            off = auto_release(arm, err)  # 每遍都一样：回到休息姿势就关扭矩
            done.append(
                dict(
                    n=n,
                    pair=pair,
                    method=m,
                    corr=CORR[m],
                    tag=tag,
                    start=start,
                    temp=temps(arm).tolist(),
                    torque_off=off,
                    ok=bad is None,
                    **stat,
                )
            )
            put()
            e = [np.linalg.norm(kin.pose(r[4])[0] - r[5]) * 1000 for r in log if r[1] == "draw"]
            if e:
                print(
                    f"  这一遍：RMS {np.sqrt(np.mean(np.square(e))):.2f} mm，最大 {max(e):.2f} mm，最多摆动 {stat['swings']} 次，峰值电流 {stat['current']:.2f} A，温度 {max(done[-1]['temp']):.0f}°C"
                )
            if bad:
                raise Stop(bad)
            if not off:
                raise Stop("没有回到休息姿势，扭矩保持开着")
            if n < len(todo) and stop():
                raise Stop("按了空格键")
    except (Stop, SafetyStop, RuntimeError, KeyboardInterrupt, AssertionError) as e:
        why = str(e) or repr(e)
    put()
    return done, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--name", default="series1")
    ap.add_argument("--first", type=int, default=1, help="从第几遍接着画")
    a = ap.parse_args()
    if a.go:
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-10)
        m = ctypes.c_uint32()  # 关掉“点一下窗口就暂停程序”的功能
        if k.GetConsoleMode(h, ctypes.byref(m)):
            k.SetConsoleMode(h, (m.value & ~0x40) | 0x80)
        key_pressed()
        k.SetThreadExecutionState(0x80000003)  # 测试期间电脑不睡眠，程序结束自动恢复
    geo = dr.Geometry(0.0)
    arm = RealArm(dt=0.02, offset=dr.load_fit()["offset"])
    if not a.go:
        t = ready(arm)
        x, tilt = dr.PLACES[PLACE]
        dr.set_tilt(tilt)
        f = dr.load_fit()
        c = dr.ControlConfig(max_joint_speed=0.25)
        k = dr.Kinematics(0.0)
        k.limits = np.column_stack(
            [
                np.maximum(k.limits[:, 0], arm.limits[:, 0]),
                np.minimum(k.limits[:, 1], arm.limits[:, 1]),
            ]
        )
        dr.plan(
            k,
            geo,
            arm._median(),
            dr.gripper_angle(arm.gripper_ticks(), arm.grip_limits, geo.m),
            dr.HouseConfig(origin_x=x, z_paper=f["table_z"] + 0.08, lift=0.02),
            c,
            f["table_z"],
        )
        arm.close()
        print(
            "检查通过，没有动手臂。温度",
            t,
            " 顺序",
            ORDER,
            f" 预计 {len(ORDER) * 2 * (95 + PAUSE + 8) / 60:.0f} 分钟",
        )
        return
    print(
        f"连续测试：{11 - a.first} 遍，约 {(11 - a.first) * 2.05:.0f} 分钟。请一直待在手臂旁边。全程人和宠物都不要进入手臂的活动范围，两遍之间也一样。出现任何不对，直接断电。不要关闭这个窗口。"
    )
    done, why = series(arm, geo, a.name, first=a.first)
    flags = arm.torque_flags()
    arm.close()
    print(
        "\n" + ("全部完成。" if why is None else f"测试已停止：{why}"),
        f"完成 {sum(d['ok'] for d in done)} 遍。",
        "扭矩已关，可以靠近手臂。"
        if not any(flags)
        else "注意：扭矩还开着，手臂靠它撑住，请不要直接断电。先扶稳手臂，再运行 release.py。",
        flush=True,
    )


if __name__ == "__main__":
    main()
