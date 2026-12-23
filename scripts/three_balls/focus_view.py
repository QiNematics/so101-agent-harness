"""腕部摄像头实时画面，用来调对焦。只打开摄像头，不连接机械臂。

    source ~/three_balls/env.sh && python ~/three_balls/focus_view.py

转动对焦环，让“清晰度”尽量高。按 q、Esc 或关掉窗口退出。
"""

import os
import threading
import tkinter as tk

import cv2
from PIL import Image, ImageTk

SIZE = (1280, 960)


class Reader(threading.Thread):
    """一直读取，只保留最新一帧，这样画面不会越来越滞后。"""

    def __init__(self, path: str) -> None:
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise SystemExit(f"打不开摄像头 {path}。可能没有插好，或正被别的程序使用。")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame = None
        self.failed = False
        self.running = True

    def run(self) -> None:
        misses = 0
        while self.running and misses < 10:
            ok, frame = self.cap.read()
            misses = 0 if ok else misses + 1
            if ok:
                self.frame = frame
        self.failed = self.running
        self.cap.release()


def main() -> None:
    reader = Reader(os.environ["WRIST_CAM"])
    root = tk.Tk()
    root.title("wrist camera focus")
    text = tk.Label(root, font=("Sans", 28, "bold"), fg="#00ff66", bg="black", text="…")
    text.pack(fill="x")
    view = tk.Label(root, bg="black")
    view.pack()
    state = {"smooth": None, "best": 0.0, "shown": None}

    def close(*_: object) -> None:
        reader.running = False
        root.destroy()

    def update() -> None:
        frame = reader.frame
        if reader.failed:
            text.config(text="摄像头断开了，请关掉窗口重新打开", fg="#ff5555")
            return
        if frame is not None and frame is not state["shown"]:
            state["shown"] = frame
            value = cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            old = state["smooth"]
            state["smooth"] = value if old is None else 0.8 * old + 0.2 * value
            state["best"] = max(state["best"], state["smooth"])
            text.config(text=f"清晰度 {state['smooth']:.0f}    最高 {state['best']:.0f}    （q 退出）")
            rgb = cv2.cvtColor(cv2.resize(frame, SIZE), cv2.COLOR_BGR2RGB)
            view.image = ImageTk.PhotoImage(Image.fromarray(rgb))
            view.config(image=view.image)
        root.after(15, update)

    for key in ("q", "<Escape>"):
        root.bind(key, close)
    root.protocol("WM_DELETE_WINDOW", close)
    reader.start()
    update()
    root.mainloop()
    reader.join(timeout=2)


if __name__ == "__main__":
    main()
