"""实时显示从臂的手腕旋转角度，用手摆姿势时看。只读：不写舵机，不改扭矩，机械臂不会自己动。

    source ~/three_balls/env.sh && python ~/three_balls/pose_view.py

只要有一个舵机开着扭矩，就拒绝启动。按 q、Esc 或关掉窗口退出，退出时释放串口。
"""

import signal
import time
import tkinter as tk
from collections import deque
from statistics import median

from PIL import Image, ImageDraw, ImageFont, ImageTk

from compare_arms import JOINTS, NAMES, make_buses

SIZE = (1100, 820)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
WRIST, TARGET = "wrist_roll", -89.5
# 第 22–50 集起始姿势的最小值和最大值
RANGES = {
    "shoulder_pan": (-3.4, 0.7),
    "shoulder_lift": (19.3, 33.0),
    "elbow_flex": (-6.0, 15.3),
    "wrist_flex": (61.0, 79.5),
    "wrist_roll": (-93.7, -83.7),
    "gripper": (1.4, 3.1),
}
GREEN, RED, WHITE, GREY, ORANGE = "#00e060", "#ff5050", "#ffffff", "#a0a0a0", "#ffb000"


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size, index=2)  # index 2：简体中文


def to_target(angle: float) -> float:
    """还要转多少度，带正负号，按最短方向。"""
    return (TARGET - angle + 180) % 360 - 180


def hint(angle: float, past: deque, now: float, wrong: bool) -> tuple[str, bool]:
    """返回提示和“是否转反了”。停住时保留上一次的判断。"""
    low, high = RANGES[WRIST]
    if low <= angle <= high:
        return "可以了", False
    old = next((a for t, a in past if now - t <= 0.8), angle)
    change = abs(to_target(angle)) - abs(to_target(old))
    if change > 1.0:
        wrong = True
    elif change < -1.0:
        wrong = False
    return ("反了，往回转" if wrong else "继续转"), wrong


def draw(pose: dict[str, float], text: str) -> Image.Image:
    image = Image.new("RGB", SIZE, "black")
    d = ImageDraw.Draw(image)
    angle = pose[WRIST]
    color = GREEN if text == "可以了" else RED
    d.text((40, 20), "手腕旋转", font=font(56), fill=WHITE)
    d.text((40, 90), f"{angle:.1f}°", font=font(170), fill=color)
    d.text((620, 130), f"目标 {TARGET}°", font=font(48), fill=WHITE)
    d.text((620, 200), f"还差 {abs(to_target(angle)):.1f}°", font=font(64), fill=color)
    d.text((40, 320), text, font=font(110), fill=color)
    y = 500
    for name in JOINTS:
        if name == WRIST:
            continue
        low, high = RANGES[name]
        value = pose[name]
        outside = max(low - value, value - high, 0)
        line = f"{NAMES[name]}  {value:.1f}   （{low} 到 {high}）"
        if outside > 5:
            line += f"   超出 {outside:.1f}"
        d.text((40, y), line, font=font(30), fill=ORANGE if outside > 5 else GREY)
        y += 46
    d.text((40, 755), "按 q 关闭", font=font(36), fill=WHITE)
    return image


def main() -> None:
    bus = make_buses()[1]
    try:
        bus.connect()
        torque = bus.sync_read("Torque_Enable", normalize=False, num_retry=3)
        on = [NAMES[name] for name, value in torque.items() if value]
        if on:
            raise SystemExit(f"这些关节的扭矩开着：{', '.join(on)}。没有打开窗口，也没有改动任何设置。")

        root = tk.Tk()
        root.title("follower pose")
        root.configure(bg="black")
        view = tk.Label(root, bg="black")
        view.pack()
        past: deque = deque(maxlen=30)
        state = {"wrong": False, "printed": 0.0, "open": True}

        def close(*_: object) -> None:
            if state["open"]:
                state["open"] = False
                root.destroy()

        def update() -> None:
            if not state["open"]:
                return
            now = time.monotonic()
            try:
                rows = [bus.sync_read("Present_Position", num_retry=2) for _ in range(5)]
                pose = {name: median(row[name] for row in rows) for name in JOINTS}
                text, state["wrong"] = hint(pose[WRIST], past, now, state["wrong"])
                past.append((now, pose[WRIST]))
                image = draw(pose, text)
                if now - state["printed"] >= 1:
                    state["printed"] = now
                    print(time.strftime("%T"), f"{pose[WRIST]:.1f}", text, flush=True)
            except (ConnectionError, RuntimeError) as error:
                image = Image.new("RGB", SIZE, "black")
                ImageDraw.Draw(image).text((40, 200), "读不到从臂\n检查电源和 USB", font=font(80), fill=RED)
                print(time.strftime("%T"), "read failed", error, flush=True)
            view.image = ImageTk.PhotoImage(image)
            view.config(image=view.image)
            root.after(max(1, 100 - int((time.monotonic() - now) * 1000)), update)

        for key in ("q", "<Escape>"):
            root.bind(key, close)
        root.protocol("WM_DELETE_WINDOW", close)
        signal.signal(signal.SIGTERM, close)
        update()
        root.lift()
        root.attributes("-topmost", True)
        root.focus_force()
        root.mainloop()
    finally:
        # disable_torque=False：断开时也不写舵机
        bus.disconnect(disable_torque=False)
        print(time.strftime("%T"), "port released", flush=True)


if __name__ == "__main__":
    main()
