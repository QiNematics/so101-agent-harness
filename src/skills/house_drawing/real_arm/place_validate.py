import numpy as np
from concurrent.futures import ProcessPoolExecutor
import arm
from paths import record
from place_sim import *

k = Kinematics(0.0)
if __name__ == "__main__":
    real = {}
    for f in ("run1_p16", "run2_p32", "run3_p32_newcal"):
        L = np.load(record(f"{f}.npz"))
        d = L["phase"] == "draw"
        e = np.array([k.pose(q)[0] for q in L["q_meas"][d]]) - L["p_des"][d]
        real[f] = strokes(e * 1000)
        print(
            f"{f:22s} rms {real[f]['rms']:.2f} max {real[f]['max']:.2f} xy {real[f]['xy']:.2f} z {real[f]['z']:.2f} strokes",
            np.round(real[f]["strokes"], 2),
        )
    R = [np.array(v["strokes"]) for v in real.values()]
    cc = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 2)
    print("真机之间的笔画相关：", cc(R[0], R[1]), cc(R[0], R[2]), cc(R[1], R[2]))
    jobs = [(0.22, 0.0, 45, 0.08, g, s, i) for g in (1, 2) for s in SETS for i in range(4)]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(simulate, jobs))
    for g in (1, 2):
        for s in SETS:
            v = [r for j, r in res if j[4] == g and j[5] == s]
            S = np.mean([r["strokes"] for r in v], 0)
            t = R[0] if g == 1 else (R[1] + R[2]) / 2
            print(
                f"P={16 * g} set {s}: rms {np.mean([r['rms'] for r in v]):.2f}±{np.std([r['rms'] for r in v]):.2f} max {np.mean([r['max'] for r in v]):.1f} xy {np.mean([r['xy'] for r in v]):.2f} z {np.mean([r['z'] for r in v]):.2f} | 笔画相关 {cc(S, t)}",
                np.round(S, 2),
            )
