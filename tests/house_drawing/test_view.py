"""窗口关闭、卡死、崩溃都不能影响控制和安全停止（仿真）；还有真实节拍的计时。"""

import time, numpy as np, pytest
import live_view as lv
from test_p32 import Arm, dr, KIN, Q0, PLAN, HOUSE, CTRL, OLD
from shake import ShakeStop

TARGET = np.array([p for p, _, d in dr.cartesian_path(HOUSE, CTRL.dt) if d])


def go(view, fault=None):
    a = Arm(fault)
    return a, *dr.execute(a, KIN, Q0, *PLAN, HOUSE, CTRL, 32, OLD, view)


REF = go(None)[1]


@pytest.mark.parametrize("case", ["ok", "freeze", "killed", "never"])
def test_control_is_identical(case):
    v = lv.Sender(
        TARGET, f"test_{case}", ("--hidden",) + (("--freeze",) if case == "freeze" else ())
    )
    try:
        assert v.wait_ready()
        if case == "killed":
            v.proc.kill()
            v.proc.wait()
        if case == "never":
            v.sock = None
        a, log, _, err = go(v)
        assert err is None and a.p[-1] == 16 and len(log) == len(REF)
        assert max(np.abs(x[3] - y[3]).max() for x, y in zip(log, REF)) == 0  # 指令逐拍完全相同
        if case == "ok":
            v.proc.wait(20)
            assert (lv.TMP / "live_test_ok.png").exists()
        if case == "killed":
            a, _, _, err = go(v, "shake")
            assert isinstance(err, ShakeStop) and a.held == 1 and a.p[-1] == 16
    finally:
        v.proc.kill()


def test_send_is_fast_when_window_frozen():
    v = lv.Sender(TARGET, "test_f", ("--hidden", "--freeze"))
    try:
        assert v.wait_ready()
        t = []
        for _ in range(20000):
            s = time.perf_counter()
            v.send("draw", Q0, TARGET[0])
            t.append(time.perf_counter() - s)
        print("send ms median/max", np.median(t) * 1e3, max(t) * 1e3)
        assert np.percentile(t, 99.9) < 0.002
    finally:
        v.proc.kill()
