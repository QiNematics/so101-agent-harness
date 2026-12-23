import json, numpy as np, pytest
import touch_check as t
from geometry import Geometry

CAL = json.loads((sorted(t.DATA.glob("calibration_new_*"))[-1] / "follower.json").read_text())
G = Geometry(0.0)


class Arm:
    grip_limits = np.array([1509.0, 2956.0])

    def __init__(s, die=10**9, wrong=False):
        s.n, s.die, s.wrong = 0, die, wrong

    def torque_flags(s):
        return [0] * 6

    def _r2(s, i, a):
        c = [c for c in CAL.values() if c["id"] == i][0]
        o = c["homing_offset"]
        return {
            31: abs(o) | (0x800 if o < 0 else 0),
            9: c["range_min"] + s.wrong,
            11: c["range_max"],
        }[a]

    def gripper_ticks(s):
        return 1520

    def read(s):
        s.n += 1
        return (
            np.full(5, np.nan)
            if s.n > s.die
            else np.array([0, 0.3, 0.3, 1, -1.5]) + (0.05 * s.n if 15 < s.n <= 30 else 0)
        )


def test_full(tmp_path):
    f = tmp_path / "a.json"
    t.check(Arm(), G, CAL, f, lambda s: "")
    assert len(json.loads(f.read_text(encoding="utf-8"))) == 7


def test_power_loss_keeps_samples(tmp_path):
    f = tmp_path / "a.json"
    with pytest.raises(RuntimeError):
        t.check(Arm(die=60), G, CAL, f, lambda s: "")
    assert len(json.loads(f.read_text(encoding="utf-8"))) == 3


def test_wrong_calibration_refused(tmp_path):
    with pytest.raises(RuntimeError):
        t.check(Arm(wrong=True), G, CAL, tmp_path / "a.json", lambda s: "")
