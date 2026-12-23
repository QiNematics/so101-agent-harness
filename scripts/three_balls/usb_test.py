"""两分钟摄像头 USB 测试。只打开两个摄像头，不连接机械臂。

    source ~/three_balls/env.sh && python ~/three_balls/usb_test.py [秒数]
"""

import os
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 120
OUT = Path.home() / "three_balls" / "camera_check"
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")


def clock() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


class Camera(threading.Thread):
    def __init__(self, name: str, path: str) -> None:
        super().__init__(daemon=True)
        self.label, self.path = name, path
        self.frame = None
        self.times: list[float] = []
        self.gaps: list[str] = []
        self.events: list[str] = []
        self.motion: list[tuple[float, float]] = []
        self.failures = self.repeats = 0
        self.running, self.start_at = True, None
        self.cap = self.open()

    def open(self):
        cap = cv2.VideoCapture(self.path, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
        return cap

    def run(self) -> None:
        misses, last, small_old, small_t = 0, None, None, 0.0
        while self.running:
            ok, frame = self.cap.read()
            now = time.perf_counter()
            if not ok:
                misses += 1
                if self.start_at:
                    self.failures += 1
                if misses == 1:
                    self.events.append(f"{clock()} 读取失败")
                    if self.frame is not None:
                        cv2.imwrite(str(OUT / f"usbtest_{STAMP}_{self.label}_before_drop{len(self.events)}.jpg"), self.frame)
                if misses >= 3:
                    self.cap.release()
                    time.sleep(0.5)
                    self.cap = self.open()
                time.sleep(0.02)
                continue
            if misses:
                self.events.append(f"{clock()} 恢复，之前失败 {misses} 次")
                misses = 0
            self.frame = frame
            if self.start_at is None or now < self.start_at:
                continue
            if self.times and now - self.times[-1] > 0.1:
                self.gaps.append(f"{clock()} {1000 * (now - self.times[-1]):.0f} ms")
            self.times.append(now)
            if last is not None and np.array_equal(frame, last):
                self.repeats += 1
            last = frame
            if now - small_t >= 0.5:  # 每半秒比较一次，用来判断画面有没有在动
                small = cv2.GaussianBlur(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120)), (5, 5), 0)
                if small_old is not None:
                    self.motion.append((now - self.start_at, float(np.mean(cv2.absdiff(small, small_old)))))
                small_old, small_t = small, now
        self.cap.release()

    def report(self) -> None:
        t = np.array(self.times)
        print(f"== {self.label} {self.path}")
        if len(t) > 1:
            d = np.diff(t) * 1000
            print(f"  {len(t)} 帧，{(len(t) - 1) / (t[-1] - t[0]):.2f} fps，中位间隔 {np.median(d):.1f} ms，最长 {d.max():.1f} ms")
        print(f"  超过 100 ms 的间隔 {len(self.gaps)}：{self.gaps[:20]}")
        print(f"  读取失败 {self.failures}，重复帧 {self.repeats}，事件 {self.events[:20]}")
        m = np.array([v for _, v in self.motion])
        if len(m):
            print(f"  每半秒画面变化：中位 {np.median(m):.2f}，最大 {m.max():.2f}")
            print("  每 10 秒平均：", [round(float(np.mean([v for s, v in self.motion if a <= s < a + 10] or [0])), 1) for a in range(0, int(SECONDS), 10)])
            for level in (1.5, 3, 6):
                print(f"  变化 > {level} 的时间约 {0.5 * int((m > level).sum()):.0f} 秒")


def main() -> None:
    cams = {"wrist": Camera("wrist", os.environ["WRIST_CAM"]), "front": Camera("front", os.environ["FRONT_CAM"])}
    for cam in cams.values():
        cam.start()
    time.sleep(2)
    root = tk.Tk()
    root.title("USB test")
    root.attributes("-topmost", True)
    text = tk.Label(root, font=("Sans", 30, "bold"), fg="#00ff66", bg="black")
    text.pack(fill="x")
    view = tk.Label(root, bg="black")
    view.pack()
    root.update()
    start = time.perf_counter()
    for cam in cams.values():
        cam.start_at = start
    print(f"测试开始 {clock()}", flush=True)
    done = {"at": None, "early": False}

    def finish(early: bool) -> None:
        if done["at"] is None:
            done.update(at=time.perf_counter(), early=early)
            for cam in cams.values():
                cam.running = False
            print(f"测试结束 {clock()}" + ("（窗口被提前关闭）" if early else ""), flush=True)

    def close() -> None:
        finish(True)
        root.destroy()

    def update() -> None:
        left = SECONDS - (time.perf_counter() - start)
        if done["at"] is None and left <= 0:
            finish(False)
        if done["at"] is None:
            text.config(text=f"请慢慢用手活动从臂的每个关节    还剩 {int(left) + 1} 秒")
        else:
            text.config(text="测试结束，请把手臂放回休息姿势", fg="#ffcc00")
            if time.perf_counter() - done["at"] > 6:
                root.destroy()
                return
        frame = cams["wrist"].frame
        if frame is not None:
            rgb = cv2.cvtColor(cv2.resize(frame, (1280, 960)), cv2.COLOR_BGR2RGB)
            view.image = ImageTk.PhotoImage(Image.fromarray(rgb))
            view.config(image=view.image)
        root.after(30, update)

    root.protocol("WM_DELETE_WINDOW", close)
    update()
    root.mainloop()
    for cam in cams.values():
        cam.join(timeout=3)
        cam.report()


if __name__ == "__main__":
    main()
