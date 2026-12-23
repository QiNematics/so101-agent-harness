"""细扫 -> 限位/间隙筛选 -> 用新的随机条件和五组摩擦参数独立验证。只计算。"""

from place_search import *

BASE = (0.22, 0.0, 45, 0.08)
OK = lambda g: g["margin"] >= 12 and g["sigma"] >= 0.05 and g["clear"] >= 55
if __name__ == "__main__":
    cand = [
        (round(x, 3), y, t, z)
        for x in np.arange(0.15, 0.191, 0.01)
        for t in (10, 20, 30)
        for y, z in ((0.0, 0.08), (0.05, 0.08), (0.0, 0.07), (0.0, 0.1))
    ] + [BASE]
    G, R = search(cand, "AC", 2)
    score = lambda c, R=R: np.mean(
        [
            np.mean([r["rms"] for r in v]) / np.mean([r["rms"] for r in R[BASE][s]])
            for s, v in R[c].items()
        ]
    )
    good = sorted((c for c in R if OK(G[c]) and c != BASE), key=score)
    print("可行", len(R), "过筛", len(good), "/", len(cand))
    for c in good[:8]:
        print(c, round(score(c), 2), {k: np.round(v, 3) for k, v in G[c].items()})
    top = (
        good[:3]
        + [c for c in ((0.18, 0.0, 30, 0.08), (0.20, 0.0, 30, 0.08)) if c not in good[:3]]
        + [BASE]
    )
    jobs = [(*c, 2, s, i) for c in top for s in SETS for i in range(100, 108)]
    with ProcessPoolExecutor(24) as ex:
        V = list(ex.map(simulate, jobs, chunksize=4))
    print("\n独立验证（8 个新随机条件 × 5 组参数，P=32）")
    b = {j[5:]: r for j, r in V if j[:4] == BASE}
    for c in top:
        q = np.array(
            [
                [r["rms"] / b[j[5:]]["rms"], r["rms"], r["max"], r["z"], r["max"] / b[j[5:]]["max"]]
                for j, r in V
                if j[:4] == c
            ]
        )
        S = np.array([x for (x,) in [(a,) for a in q[:, 0]]]).reshape(5, 8).mean(1)
        print(
            c,
            f"RMS 比 {q[:, 0].mean():.2f} (单次 {np.percentile(q[:, 0], 10):.2f}-{np.percentile(q[:, 0], 90):.2f}, 各组 {S.round(2)}) RMS {q[:, 1].mean():.2f} max {q[:, 2].mean():.1f} 最大比 {q[:, 4].mean():.2f} z {q[:, 3].mean():.2f}, 单次更好的比例 {np.mean(q[:, 0] < 1):.2f}",
        )
