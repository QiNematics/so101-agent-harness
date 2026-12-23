"""从真机记录估计指令延迟：把目标推迟若干毫秒再重放，每个延迟都重新选最合适的摩擦参数，看误差哪里最小。"""

from fit import *


def one(a):
    k, ms = a
    rng = np.random.default_rng(1)
    B = np.array(
        json.load(open(__import__("pathlib").Path(__file__).with_name("fit.json")))[str(k)][0]
    )
    P = np.vstack([B, B * np.exp(rng.normal(0, 0.2, (250, 6)))])
    P[:, 1] = np.minimum(P[:, 1], 1)
    n = round(ms / 2)
    E = 0
    for f in list(RUNS)[1:]:
        c, q, G = load(f)
        s = Servo(np.full(len(P), q[0, k]), P[:, 0], P[:, 0] * P[:, 1], P[:, 2], 2, vmin=P[:, 5])
        hist = np.repeat(c[:, k], 10)
        hist = np.r_[np.full(n, hist[0]), hist][: len(c) * 10]
        Y = []
        for i in range(len(c)):
            g = G[i, k] * P[:, 3] + P[:, 4]
            for j in range(10):
                sub(s, hist[i * 10 + j], g)
            Y.append(s.q)
        E = E + ((np.array(Y) - q[:, k : k + 1]) ** 2).mean(0) / 3
    return float(np.sqrt(E.min()))


import servo


def sub(s, c, g):
    o = servo.SUB
    servo.SUB = 1
    s.step(c, g)
    servo.SUB = o


if __name__ == "__main__":
    D = (0, 6, 12, 20, 30, 40, 60)
    with ProcessPoolExecutor(20) as ex:
        R = np.array(list(ex.map(one, [(k, d) for k in range(5) for d in D]))).reshape(5, -1)
    print("延迟 ms", D)
    [print(n, r.round(2)) for n, r in zip(("pan", "lift", "elbow", "wrist", "roll"), R)]
    print("平均", R.mean(0).round(3))
