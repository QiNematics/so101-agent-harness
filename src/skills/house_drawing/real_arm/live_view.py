"""实时轨迹窗口。独立进程，只收数据；控制程序不等它，也不依赖它。
Sender 在控制程序里用；直接运行本文件就是窗口本身。"""

import socket, struct, subprocess, sys, time
from pathlib import Path
import numpy as np
from paths import LOGS as TMP

HERE = Path(__file__).resolve().parent
PHASES = ["rest", "raise", "test", "move", "pen", "draw", "back", "lower", "done", "stopped"]
LABEL = dict(
    rest="准备 ready",
    **{"raise": "抬起 lifting"},
    test="小幅试动 small test",
    move="去起点 to start",
    pen="就位 in place",
    draw="正在画 drawing",
    back="返回 returning",
    lower="放下 lowering",
    done="完成 done",
    stopped="已停止 STOPPED",
)
FMT = struct.Struct("<Bd8d")


class Sender:
    """send() 从不阻塞，也从不抛出异常。"""

    def __init__(self, target, tag, extra=()):
        self.proc = self.sock = None
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            s.close()
            np.save(TMP / "live_target.npy", target)
            self.ready = TMP / f"live_ready_{port}"
            self.proc = subprocess.Popen(
                [sys.executable, str(HERE / "live_view.py"), str(port), tag, *extra],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=open(TMP / "live_view.log", "w"),
                creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
            self.addr = ("127.0.0.1", port)
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setblocking(False)
        except Exception as e:
            print("实时窗口没有打开，不影响画图：", e)

    def wait_ready(self, seconds=15):
        """只在开扭矩之前调用。"""
        end = time.time() + seconds
        while self.proc and time.time() < end and self.proc.poll() is None:
            if self.ready.exists():
                self.ready.unlink()
                return True
            time.sleep(0.1)
        return False

    def send(self, phase, q, p_des=None, t=None):
        try:
            self.sock.sendto(
                FMT.pack(
                    PHASES.index(phase),
                    time.perf_counter() if t is None else t,
                    *q,
                    *(p_des if p_des is not None else (np.nan,) * 3),
                ),
                self.addr,
            )
        except Exception:
            pass


def window(port, tag, show=True, freeze=False):
    import tkinter as tk
    from PIL import Image, ImageDraw, ImageFont, ImageTk
    import arm  # noqa: F401
    from so101_house.kinematics import Kinematics

    kin = Kinematics(0.0)
    T = np.load(TMP / "live_target.npy") * 1000
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 16)
    s.bind(("127.0.0.1", port))
    s.setblocking(False)
    W, H = 1240, 700

    def font(n):
        for f in ("C:/Windows/Fonts/msyh.ttc", "NotoSansCJK-Regular.ttc", "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(f, n)
            except OSError:
                pass
        return ImageFont.load_default(n)

    F, FB = font(16), font(22)
    RED, BLUE, GREY = (205, 30, 30), (30, 90, 200), (165, 165, 165)
    c = (T.min(0) + T.max(0)) / 2
    k = 540 / (np.ptp(T[:, 0]) + 16)
    top = lambda p: (300 - (p[1] - c[1]) * k, 385 - (p[0] - c[0]) * k)
    secs = len(T) * 0.02
    X0, X1 = 680, 1215
    px = lambda t: X0 + (X1 - X0) * min(t / secs, 1)
    R1, R2 = 10.0, 10.0  # mm
    y1 = lambda v: 225 - np.clip(v, -R1, R1) / R1 * 125
    y2 = lambda v: 620 - np.clip(v, 0, R2) / R2 * 220
    bg = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(bg)
    d.text((20, 10), "俯视 Top view", fill="black", font=FB)
    d.text(
        (20, 44),
        "灰 grey: 目标 target    红 red: 实际，按编码器推算 actual, from encoders",
        fill="black",
        font=F,
    )
    d.line([top(p) for p in T], fill=GREY, width=6)
    d.text((X0, 60), "高度偏差 Height error (mm)，向上为偏高 up = too high", fill="black", font=F)
    d.text((X0, 365), "夹爪尖总误差 Total tip error (mm)", fill="black", font=F)
    for v in (-10, -5, 0, 5, 10):
        d.line([(X0, y1(v)), (X1, y1(v))], fill=(120,) * 3 if v == 0 else (225,) * 3)
        d.text((X0 - 34, y1(v) - 11), f"{v}", fill="black", font=F)
    for v in (0, 2, 4, 6, 8, 10):
        d.line([(X0, y2(v)), (X1, y2(v))], fill=(225,) * 3)
        d.text((X0 - 34, y2(v) - 11), f"{v}", fill="black", font=F)
    for t in range(0, int(secs) + 1, 10):
        d.text((px(t) - 8, 625), f"{t}s", fill="black", font=F)
    A, E, st = [], [], dict(phase="rest", pos=None, t0=None, saved=False, dirty=True)
    base = bg.copy()
    bd = ImageDraw.Draw(base)

    def drain():
        for _ in range(500):
            try:
                m = s.recv(256)
            except BlockingIOError:
                return
            except OSError:
                continue
            ph, t, *v = FMT.unpack(m)
            st["phase"] = PHASES[ph]
            st["dirty"] = True
            if PHASES[ph] in ("done", "stopped"):
                continue
            p = kin.pose(np.array(v[:5]))[0] * 1000
            st["pos"] = p
            if PHASES[ph] == "draw":
                st["t0"] = st["t0"] or t
                e = p - np.array(v[5:]) * 1000
                A.append(p)
                E.append((t - st["t0"], e[2], np.linalg.norm(e)))
                if len(A) > 1:
                    a, b = E[-2:]
                    bd.line([top(A[-2]), top(A[-1])], fill=RED, width=3)
                    bd.line([(px(a[0]), y1(a[1])), (px(b[0]), y1(b[1]))], fill=BLUE, width=2)
                    bd.line([(px(a[0]), y2(a[2])), (px(b[0]), y2(b[2]))], fill=RED, width=2)

    def frame():
        im = base.copy()
        g = ImageDraw.Draw(im)
        g.text(
            (X0, 12),
            f"{tag}   状态 Status: {LABEL[st['phase']]}",
            fill=RED if st["phase"] == "stopped" else "black",
            font=FB,
        )
        if st["pos"] is not None:
            x, y = top(st["pos"])
            x, y = np.clip(x, 12, 600), np.clip(y, 55, H - 12)
            g.ellipse([x - 8, y - 8, x + 8, y + 8], outline="black", width=3)
        if E:
            e = np.array(E)[:, 2]
            g.text(
                (X0, 660),
                f"现在 now {e[-1]:.1f}  平均 mean {e.mean():.2f}  最大 max {e.max():.2f} mm",
                fill="black",
                font=FB,
            )
        return im

    def update():
        drain()
        if st["phase"] in ("done", "stopped") and not st["saved"]:
            frame().save(TMP / f"live_{tag}.png")
            st["saved"] = True

    (TMP / f"live_ready_{port}").touch()
    if freeze:
        time.sleep(3600)
    if not show:
        while not st["saved"]:
            update()
            time.sleep(0.05)
        return
    root = tk.Tk()
    root.title(
        "SO-101 实时轨迹 Live path（关掉窗口不影响手臂 / closing it does not affect the arm）"
    )
    root.resizable(False, False)
    lab = tk.Label(root)
    lab.pack()
    root.lift()
    root.bind("<space>", lambda e: (TMP / "live_stop").touch())  # 连续测试时：空格 = 停止测试

    def tick():
        update()
        if st["dirty"]:
            st["dirty"] = False
            lab.im = ImageTk.PhotoImage(frame())
            lab.configure(image=lab.im)
        root.after(80, tick)

    tick()
    root.mainloop()


if __name__ == "__main__":
    window(int(sys.argv[1]), sys.argv[2], "--hidden" not in sys.argv, "--freeze" in sys.argv)
