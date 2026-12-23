"""按预先定好的方法比较新旧控制器。用法：python series_eval.py [系列名]"""

import json, sys
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "algo"))
import series as S
from paths import record
from sim import real

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


def evaluate(name):
    d = json.loads(record(f"{name}.json").read_text(encoding="utf-8"))
    P = [p for p in d["passes"] if p["ok"]]
    M = {p["n"]: real(S.logfile(p["tag"]).stem, "near", 2) for p in P}
    print("遍 对 方法  轮廓RMS  时间RMS  最大  锯齿  摆动 电流  温度")
    [
        print(
            f"{p['n']:2d} {p['pair']}  {p['method']}   {M[p['n']]['con']:.3f}   {M[p['n']]['rms']:.3f}  {M[p['n']]['max']:.2f}  {M[p['n']]['jag']:.3f}  {p['swings']}  {p['current']:.2f}  {max(p['temp']):.0f}"
        )
        for p in P
    ]
    pairs = [k for k in sorted({p["pair"] for p in P}) if sum(p["pair"] == k for p in P) == 2]
    get = lambda k, m, c: next(M[p["n"]][c] for p in P if p["pair"] == k and p["method"] == m)
    out = {}
    for c, n in (
        ("con", "轮廓 RMS（主指标）"),
        ("rms", "按时间 RMS"),
        ("max", "最大误差"),
        ("jag", "锯齿"),
    ):
        a, b = (np.array([get(k, m, c) for k in pairs]) for m in "旧新")
        x = b - a
        h = T95[len(x) - 1] * x.std(ddof=1) / len(x) ** 0.5 if len(x) > 1 else np.nan
        out[c] = dict(
            old=(a.mean(), a.std(ddof=1)),
            new=(b.mean(), b.std(ddof=1)),
            diff=x.mean(),
            lo=x.mean() - h,
            hi=x.mean() + h,
            better=int((x < 0).sum()),
            pairs=len(x),
        )
        print(
            f"{n}: 旧 {a.mean():.3f}±{a.std(ddof=1):.3f}  新 {b.mean():.3f}±{b.std(ddof=1):.3f}  差 {x.mean():+.3f} mm，95% 区间 [{x.mean() - h:+.3f}, {x.mean() + h:+.3f}]（{100 * x.mean() / a.mean():+.0f}%），{(x < 0).sum()}/{len(x)} 对更好"
        )
    if "con" in out and len(pairs) > 1:
        print(
            "结论（预定规则）：",
            "新方法更好"
            if out["con"]["hi"] < 0
            else "新方法更差"
            if out["con"]["lo"] > 0
            else "看不出差别",
        )
    if d["stopped"]:
        print("提前停止：", d["stopped"])
    return out


if __name__ == "__main__":
    evaluate(sys.argv[1] if len(sys.argv) > 1 else "series1")
