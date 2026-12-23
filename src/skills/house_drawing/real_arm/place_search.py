"""扫描房子的位置、高度和夹爪前倾角：仿真误差 + 几何指标 + 限位和间隙。只计算。"""

import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from place_sim import *
from geometry import Geometry
from zero_fit import load_fit


def geo_job(a):
    (x, y, tilt, z), cands, off, lim = a
    try:
        kin = Kinematics(0.0)
        kin.limits = np.column_stack(
            [np.maximum(kin.limits[:, 0], lim[:, 0]), np.minimum(kin.limits[:, 1], lim[:, 1])]
        )
        path, r, c = reference(x, y, tilt, z, kin)
    except SafetyStop:
        return a[0], None
    g = Geometry(0.0)
    v = np.gradient(r, DT, axis=0)
    s = r[::40]
    J = (
        np.array([np.linalg.norm(kin.reduced_jacobian(q)[:3], axis=0) for q in s]) * 1000 * RAD
    )  # 每刻度移动 mm
    cl = (
        min(
            min((p := g.lowest(q - off + o, -0.16))[2] + p[0] * t for q in s) + h
            for o, t, h in cands.values()
        )
        - TABLE
    )
    return a[0], dict(
        margin=float(np.degrees(np.min(np.minimum(r - kin.limits[:, 0], kin.limits[:, 1] - r)))),
        sigma=float(min(np.linalg.svd(kin.reduced_jacobian(q), compute_uv=False)[-1] for q in s)),
        clear=cl * 1000,
        step=float(np.sqrt((J[:, :4] ** 2).sum(1).mean()) * 6),
        rev=[int(np.sum(np.diff(np.sign(v[np.abs(v[:, c]) > 1e-4, c])) != 0)) for c in (1, 2)],
        slow=[float(np.mean(np.abs(v[:, c]) < 0.03)) for c in (1, 2)],
    )


def servo_limits(off):
    c = [*json.loads((load_fit()["calibration"]).read_text()).values()][:5]
    return (
        np.array(
            [
                [
                    (a - (d["range_min"] + d["range_max"]) / 2) * RAD
                    for a in (d["range_min"], d["range_max"])
                ]
                for d in c
            ]
        )
        + off[:, None]
    )


def search(cand, sets, seeds, gain=2):
    f = load_fit()
    lim = servo_limits(f["offset"])
    with ProcessPoolExecutor(24) as ex:
        G = dict(ex.map(geo_job, [(c, f["candidates"], f["offset"], lim) for c in cand]))
        ok = [c for c in cand if G[c]]
        R = {}
        for j, r in ex.map(
            simulate,
            [(*c, gain, s, i) for c in ok for s in sets for i in range(seeds)],
            chunksize=4,
        ):
            if r:
                R.setdefault(j[:4], {}).setdefault(j[5], []).append(r)
    return G, R


if __name__ == "__main__":
    cand = [
        (round(x, 3), 0.0, t, 0.08)
        for t in (0, 15, 30, 45, 60, 75)
        for x in np.arange(0.12, 0.281, 0.02)
    ]
    G, R = search(cand, "ABC", 2)
    base = {s: np.mean([r["rms"] for r in v]) for s, v in R[(0.22, 0.0, 45, 0.08)].items()}
    rows = [
        (np.mean([np.mean([r["rms"] for r in v]) / base[s] for s, v in R[c].items()]), c) for c in R
    ]
    print("比值 = 相对现在位置 (0.22, 45°) 的 RMS，三组摩擦参数平均；可行", len(R), "/", len(cand))
    for ratio, c in sorted(rows)[:16] + [r for r in rows if r[1] == (0.22, 0.0, 45, 0.08)]:
        g = G[c]
        print(
            f"x {c[0]:.2f} tilt {c[2]:2d} ratio {ratio:.2f} per-set",
            [round(np.mean([r["rms"] for r in v]) / base[s], 2) for s, v in R[c].items()],
            f"z {np.mean([r['z'] for v in R[c].values() for r in v]):.2f} step {g['step']:.1f}mm rev {g['rev']} slow {np.round(g['slow'], 2)} margin {g['margin']:.0f}° sigma {g['sigma']:.3f} clear {g['clear']:.0f}",
        )
