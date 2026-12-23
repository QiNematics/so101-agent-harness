"""真实串口上的节拍测试：只读位置，扭矩关闭，不发目标。比较无窗口、正常、卡死、被强行关闭。"""

import time

import live_view as lv
import numpy as np
from arm import RealArm
from paths import record


def loop(arm, q, p, view, kill=False, n=400):
    work, late, following = [], 0, time.perf_counter()
    for i in range(n):
        start = time.perf_counter()
        arm.read()
        if view:
            view.send("draw", q[i * 4], p[i * 4])
        if kill and i == 150:
            view.proc.kill()
        work.append(time.perf_counter() - start)
        following += 0.02
        if time.perf_counter() > following:
            late += 1
            following = time.perf_counter()
        while (left := following - time.perf_counter()) > 0:
            time.sleep(left - 0.002 if left > 0.004 else 0)
    w = np.array(work) * 1e3
    return f"work ms median {np.median(w):.2f} p99 {np.percentile(w, 99):.2f} max {w.max():.2f}, late {late}/{n}"


def main():
    log = np.load(record("run2_p32.npz"))
    drawing = log["phase"] == "draw"
    q, p = log["q_meas"][drawing], log["p_des"][drawing]
    arm = RealArm()
    if any(arm.torque_flags()):
        arm.close()
        raise SystemExit("有舵机扭矩开着，不测。")
    print("no window ", loop(arm, q, p, None))
    for case in ("open", "frozen", "killed"):
        view = lv.Sender(p, "timing", ("--freeze",) if case == "frozen" else ())
        ready = view.wait_ready()
        time.sleep(0.5)
        print(f"{case:10s}", loop(arm, q, p, view, case == "killed"), "ready", ready, flush=True)
        if case == "open":
            view.send("done", np.zeros(5))
            time.sleep(0.6)
        view.proc.kill()
    arm.close()


if __name__ == "__main__":
    main()
