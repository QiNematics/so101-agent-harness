import sys, numpy as np, time
from concurrent.futures import ProcessPoolExecutor
from sim import *

IK = dict(ctl="ik")


def conds(n, s0, jit=0.25, scale=0.15):
    return [dict(set=(s0 + i) % 10, scale=scale, jit=jit, seed=s0 + i) for i in range(n)]


def compare(V, places, C, g=2, workers=20):
    J = [(o, p, g, c) for o in V.values() for p in places for c in C]
    with ProcessPoolExecutor(workers) as ex:
        R = list(ex.map(simulate, J, chunksize=2))
    n = len(places) * len(C)
    T = {name: R[i * n : (i + 1) * n] for i, name in enumerate(V)}
    b = next(iter(T.values()))
    print(
        f"{'方案':34s} T s  rms        max        轮廓rms    轮廓max    锯齿       角   峰力 均力 指令/s 摆动 关节速 较好次数(轮廓/锯齿)"
    )
    for name, r in T.items():
        m = lambda k: f"{np.mean([x[k] for x in r]):5.2f}±{np.std([x[k] for x in r]):4.2f}"
        w = [sum(x[k] < y[k] for x, y in zip(r, b)) for k in ("con", "jag")]
        print(
            f"{name:34s} {r[0]['T']:3.0f} {m('rms')} {m('max')} {m('con')} {m('cmax')} {m('jag')} {np.mean([x['corner'] for x in r]):4.2f} {np.mean([x['eff'] for x in r]):4.0f} {np.mean([x['effr'] for x in r]):4.0f} {np.mean([x['cmdv'] for x in r]):5.0f} {np.max([x['swings'] for x in r]):3d} {r[0]['jv']:.2f}  {w[0]}/{w[1]} of {n}",
            flush=True,
        )
    return T


if __name__ == "__main__":
    for a in [
        ("quintic", 0.01),
        ("trap", 0.01, 0.1),
        ("trap", 0.02, 0.1),
        ("blend", 0.01, 0.1, 0.0005),
        ("blend", 0.02, 0.1, 0.0005),
        ("blend", 0.02, 0.1, 0.001),
    ]:
        P, V, Q, c = reference("near", *a)
        print(
            a,
            "时间",
            len(P) * DT,
            "离各角最近 mm",
            (np.array([np.linalg.norm(P - x, axis=1).min() for x in c[1:-1]]) * 1000).round(2),
            "关节峰速",
            np.abs(np.gradient(Q, DT, axis=0)).max(0).round(3),
            "加速度",
            np.abs(np.gradient(np.gradient(Q, DT, axis=0), DT, axis=0)).max().round(1),
        )
    V = {"现在": {}}
    for f in (2, 6, 8):
        V[f"cart 反馈 {f}"] = dict(fb=f)
    for a in [
        ("trap", 0.01, 0.1),
        ("trap", 0.02, 0.1),
        ("trap", 0.03, 0.15),
        ("quintic", 0.02),
        ("blend", 0.01, 0.1, 0.0005),
        ("blend", 0.02, 0.1, 0.0005),
        ("blend", 0.03, 0.1, 0.001),
    ]:
        V["路径 " + " ".join(map(str, a))] = dict(path=a)
    for ff in (0.5, 1, 1.5):
        V[f"cart+摩擦前馈 {ff}"] = dict(ff=ff)
    V["cart+前馈1 提前40ms"] = dict(ff=1, lead=0.04)
    V["cart+重力前馈"] = dict(gff=1)
    V["cart+粘性前馈"] = dict(vlag=1)
    for d in (2, 4, 8):
        V[f"cart+抖动 {d}"] = dict(dith=d)
    for ki in (0.5, 1.5, 4):
        V[f"IK 积分{ki}"] = dict(IK, ki=ki)
    V["IK 积分4 死区1"] = dict(IK, ki=4, db=1)
    V["IK 积分4 泄漏.5"] = dict(IK, ki=4, leak=0.5)
    for kp in (0.5, 1, 2):
        V[f"IK 积分1.5 比例{kp}"] = dict(IK, kp=kp)
    for e in (0.5, 1, 1.5):
        V[f"IK 误差方向补偿{e}"] = dict(IK, eps=e)
    V["cart+误差方向补偿1"] = dict(eps=1)
    t = time.time()
    compare(V, ["near"], conds(12, 0))
    print("用时", round(time.time() - t))
