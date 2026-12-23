"""发抖检测的测试，不连接手臂。"""

import numpy as np, pytest
from paths import record
from arm import RAD
from shake import ShakeDetector, ShakeStop

L = np.load(record("run1_p16.npz"))


def test_first_run_has_no_false_alarm():
    d = ShakeDetector()
    for q in L["q_meas"]:
        d(q, np.zeros(5))


@pytest.mark.parametrize("hz", [3, 6, 12, 20])
def test_detects_oscillation(hz):
    d = ShakeDetector()
    with pytest.raises(ShakeStop):
        for i in range(100):
            d(np.full(5, 5 * RAD * np.sin(2 * np.pi * hz * i * 0.02 + 0.3)), np.zeros(5))
