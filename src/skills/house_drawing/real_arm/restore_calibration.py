"""把备份里的旧标定写回舵机并逐项读回。扭矩关闭；ID 和波特率不写。
用法：python restore_calibration.py [备份文件夹] [--rewrite]   （--rewrite：数值相同也重写一遍，用来验证写入通路）"""

import json, sys, time
from pathlib import Path
import scservo_sdk as s
from paths import OLD_CAL, follower_port

NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAL = {31, 32, 9, 10, 11, 12}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    folder = Path(args[0]) if args else OLD_CAL
    want = json.loads((folder / "registers.json").read_text())["registers"]
    p = s.PortHandler(follower_port())
    assert p.openPort() and p.setBaudRate(1_000_000), "打不开串口"
    h = s.PacketHandler(0)

    def rd(i, a, n=1):
        for _ in range(20):
            v, r, _e = (h.read1ByteTxRx if n == 1 else h.read2ByteTxRx)(p, i, a)
            if r == 0:
                return v
        raise RuntimeError(f"读 {i} 号寄存器 {a} 失败")

    def wr(i, a, v, n=1):
        for _ in range(8):
            (h.write1ByteTxRx if n == 1 else h.write2ByteTxRx)(p, i, a, v)
            time.sleep(0.02)
            if rd(i, a, n) == v:
                return
        raise RuntimeError(f"写 {i} 号寄存器 {a} 失败")

    bad = []
    for i, n in enumerate(NAMES, 1):
        try:
            w = want[n]
            if rd(i, 40):
                wr(i, 40, 0)
            wr(i, 55, 0)
            for a in (31, 9, 11):  # 标定：整字写入
                v = w[str(a)] | w[str(a + 1)] << 8
                if "--rewrite" in sys.argv or rd(i, a, 2) != v:
                    wr(i, a, v, 2)
            for a in [*range(7, 40), *range(80, 87)]:  # 其余被改过的设置
                if a not in CAL and rd(i, a) != w[str(a)]:
                    wr(i, a, w[str(a)])
            wr(i, 55, w["55"])
            diff = [a for a in [*range(0, 40), 55, *range(80, 87)] if rd(i, a) != w[str(a)]]
            print(n, "与备份一致" if not diff else f"不一致：{diff}")
            bad += diff
        except RuntimeError as e:
            print(n, e)
            bad.append(n)
    print("扭矩：", [rd(i, 40) for i in range(1, 7)])
    p.closePort()
    print("恢复完成" if not bad else "没有完全恢复，请不要使用手臂")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
