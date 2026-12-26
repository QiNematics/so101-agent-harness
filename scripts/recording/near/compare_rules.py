"""新旧模型对比的规则。2026-12-26 写好，录制、训练和对比都还没有开始。看到对比结果以后不能再改。

怎么试
- 摆法在 plan_compare.json：补录范围里 12 个位置，别处 4 个位置，每个位置三种颜色各一次，一共 48 对，96 次。
- 一对：同一个摆法、同一个球，旧模型和新模型各试一次，摆回原位再试第二次。谁先谁后写在计划里。
- 两边程序完全一样：同一个 agent，都有合拢检查，--tries 1。只换模型。
- 旧模型是 act_marked_v2 第 100000 步。新模型用哪一步，要在上手臂之前只看离线结果定好。
- 灯光、相机和盒子先按平时的办法检查。做满 96 次再看成绩。有危险随时停；停了就如实写没有做完。

怎么算一次成功
- 模型第一次合拢就夹住球，而且这个球进了盒子。
- 叫人、没夹住、碰走球、没有动起来、放偏，都算失败。
- 只有外来的意外（人或猫碰到、停电）可以重做这一对的两次。

怎么算有用（ALPHA、BESIDE_CM 和 WORSE）
- 只看补录范围里的 36 对。主要看成功：只有一边成功的那些对里，新模型赢得够多（单边 p < 0.05）。
- 再看手伸得远不远：模型第一次要合拢时，手比球多伸出多少厘米，取绝对值。新模型的中位数至少小 0.3 cm，
  而且成对比较单边 p < 0.05，算“对得更准”。
- 别处 12 对只当警报：新模型比旧模型净多失败 3 次或更多，就不换。没有响，不等于证明了没有变差。
"""

from math import comb

ALPHA, BESIDE_CM, WORSE = 0.05, 0.3, 3


def one_sided(wins: int, losses: int) -> float:
    """如果新旧一样好，新模型至少赢这么多次的机会。"""
    n = wins + losses
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2**n


def middle(values: list) -> float:
    s = sorted(values)
    return (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2


def count(pairs: list) -> dict:
    wins = sum(p["new"] and not p["old"] for p in pairs)
    losses = sum(p["old"] and not p["new"] for p in pairs)
    return {"pairs": len(pairs), "old": sum(p["old"] for p in pairs), "new": sum(p["new"] for p in pairs), "wins": wins, "losses": losses}


def decide(pairs: list) -> dict:
    """pairs：每对一个字典，where、old、new（成功没有），old_cm、new_cm（手多伸出多少，没有合拢就是 None）。"""
    near, far = ([p for p in pairs if p["where"] == w] for w in ("补录范围里", "别处"))
    if len(near) != 36 or len(far) != 12:
        raise ValueError(f"没有做满：补录范围里 {len(near)}/36 对，别处 {len(far)}/12 对。不下结论。")
    a, b = count(near), count(far)
    p = one_sided(a["wins"], a["losses"])
    both = [(abs(x["old_cm"]), abs(x["new_cm"])) for x in near if x.get("old_cm") is not None and x.get("new_cm") is not None]
    closer = p_closer = None
    if both:
        closer = middle([o for o, _ in both]) - middle([n for _, n in both])
        p_closer = one_sided(sum(n < o for o, n in both), sum(n > o for o, n in both))
    better, truer = p < ALPHA, bool(both) and closer >= BESIDE_CM and p_closer < ALPHA
    if b["losses"] - b["wins"] >= WORSE:
        words = "别处变差了，不换。"
    elif better:
        words = "补录有用，可以换成新模型。"
    elif truer:
        words = "手对得更准，但没有证明夹得更多。先不说有用。"
    else:
        words = "没有证明有用，继续用旧模型。"
    return {"near": a, "elsewhere": b, "p": p, "closer_cm": closer, "p_closer": p_closer, "both_closed": len(both), "result": words}
