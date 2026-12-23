"""把一份记录重放到实时窗口，生成最终画面。用法：python replay_view.py run3_p32_newcal"""

import sys, time
import numpy as np
from live_view import Sender
from paths import LOGS, record

if __name__ == "__main__":
    tag = sys.argv[1]
    L = np.load(record(f"{tag}.npz"))
    d = np.flatnonzero(L["phase"] == "draw")
    f = LOGS / f"live_{tag}.png"
    v = Sender(L["p_des"][d], tag, ("--hidden",))
    assert v.wait_ready()
    for n, i in enumerate(d):
        v.send("draw", L["q_meas"][i], L["p_des"][i], L["t"][i])
        if n % 50 == 0:
            time.sleep(0.06)
    time.sleep(0.3)
    v.send("done", np.zeros(5))
    v.proc.wait(20)
    print("已保存", f.name)
