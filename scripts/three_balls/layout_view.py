"""前方摄像头实时画面，叠加鼠标垫和盒子的参考轮廓，用来把它们摆回原位。只打开前方摄像头，不连接机械臂。

    source ~/three_balls/env.sh && python ~/three_balls/layout_view.py

先摆鼠标垫，再摆盒子。空格：叠加参考图片。按 q、Esc 或关掉窗口退出，退出时释放摄像头。
录制前一定要先关掉这个窗口，否则 record.sh 打不开摄像头。

    --file 图片    用保存的图片代替摄像头
    --save 图片    不开窗口，把结果画到这张图片里（和 --file 一起用）
"""

import argparse
import json
import os
import signal
import subprocess
import threading
import time
import tkinter as tk
from collections import deque

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(HERE, "reference")
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
SCALE, BAR = 1.8, 150
LIMIT_CM = 0.5
GREEN, RED, WHITE, GREY = "#00e060", "#ff5050", "#ffffff", "#a0a0a0"


def rotation(w: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(w, float))[0]


class Shape:
    """参考轮廓上的点。偏移 = (离机械臂方向 cm, 画面右方向 cm, 角度)，在桌面平面里计算。"""

    def __init__(self, points: list, normals: list, height: float, camera: np.ndarray, kind: str) -> None:
        self.camera, self.kind = camera, kind
        self.pixels, self.normals = np.array(points, float), np.array(normals, float)
        f, rot, pos = camera[0], rotation(camera[1:4]), camera[4:7]
        rays = np.column_stack([(self.pixels - [320, 240]) / f, np.ones(len(self.pixels))]) @ rot
        self.table = (pos + rays * ((height - pos[2]) / rays[:, 2])[:, None])[:, :2] * 100
        self.height, self.center = height, self.table.mean(0)

    def moved(self, offset: np.ndarray) -> np.ndarray:
        c, s = np.cos(np.radians(offset[2])), np.sin(np.radians(offset[2]))
        return (self.table - self.center) @ np.array([[c, s], [-s, c]]) + self.center + offset[:2]

    def project(self, offset: np.ndarray) -> np.ndarray:
        xyz = np.column_stack([self.moved(offset) / 100, np.full(len(self.table), self.height)])
        cam = (xyz - self.camera[4:7]) @ rotation(self.camera[1:4]).T
        return 320 * np.array([1, 0.75]) + self.camera[0] * cam[:, :2] / cam[:, 2:]

    def response(self, maps: dict, pixels: np.ndarray) -> np.ndarray:
        """每个点像不像轮廓：盒子看黄色边，鼠标垫看垂直方向的明暗变化。范围 0 到 1。"""

        def sample(image: np.ndarray, p: np.ndarray) -> np.ndarray:
            p = p.astype(np.float32)
            return cv2.remap(image, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderValue=float("nan"))

        if self.kind == "box":
            return np.clip(np.nan_to_num(sample(maps["yellow"], pixels)) / 60, 0, 1)
        normals = self.normals[:, None] if pixels.ndim == 3 else self.normals
        step = sample(maps["gray"], pixels + 4 * normals) - sample(maps["gray"], pixels - 4 * normals)
        return np.clip(np.nan_to_num(step) / 8, 0, 1)

    def locate(self, maps: dict) -> tuple[np.ndarray | None, float]:
        """返回偏移和能看清的比例。看不清时偏移是 None，不猜数字。"""
        best, offset = -1.0, np.zeros(3)
        for step, span in ((0.6, 6.0), (0.2, 0.6)):
            start = offset.copy()
            for angle in (-6, -3, 0, 3, 6) if span > 1 else (-1.5, 0, 1.5):
                for dx in np.arange(-span, span + 0.01, step):
                    for dy in np.arange(-span, span + 0.01, step):
                        trial = start + [dx, dy, angle]
                        name = {"box": "yellow", "mat": "gray"}[self.kind]
                        use = {**maps, name: maps[name + "_soft"]} if span > 1 else maps
                        value = self.response(use, self.project(trial)).mean()
                        if value > best + 1e-6:
                            best, offset = value, trial
            best = -1.0
        reach = np.arange(-10, 10.1, 0.5)
        good = np.zeros(len(self.table), bool)
        for turn in range(8):
            pixels = self.project(offset)
            profile = self.response_raw(maps, pixels, reach)
            peak = profile.argmax(1)
            inner = (peak > 0) & (peak < len(reach) - 1)
            strong = profile.max(1) > (25 if self.kind == "box" else 5)
            error = reach[peak]
            # 盒子移动 2 cm 时，相机模型本身有 4–5 像素误差，所以盒子放宽一些
            limit = 10 if turn < 2 else 6 if self.kind == "box" else 4 if turn < 4 else 2
            good = inner & strong & (np.abs(error - np.median(error[inner & strong]) * (turn < 2)) < limit) if (inner & strong).any() else good * False
            if good.sum() < 12:
                return None, float(good.mean())
            jacobian = np.column_stack(
                [((self.project(offset + d) - pixels) * self.normals).sum(1) / 0.01 for d in np.eye(3) * 0.01]
            )[good]
            normal_matrix = jacobian.T @ jacobian
            if np.linalg.cond(normal_matrix) > 1e5:
                return None, float(good.mean())
            offset = offset + np.linalg.solve(normal_matrix, jacobian.T @ error[good])
        share = float(good.mean())
        seen = np.abs(self.normals[good]).max(0).min() if good.any() else 0  # 要同时看到横边和竖边
        if share < 0.55 or seen < 0.6 or np.abs(offset[:2]).max() > 8 or abs(offset[2]) > 15:
            return None, share
        return offset, share

    def response_raw(self, maps: dict, pixels: np.ndarray, reach: np.ndarray) -> np.ndarray:
        line = pixels[:, None] + reach[None, :, None] * self.normals[:, None]

        def sample(image: np.ndarray, p: np.ndarray) -> np.ndarray:
            p = p.astype(np.float32)
            return cv2.remap(image, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderValue=float("nan"))

        if self.kind == "box":
            return np.nan_to_num(sample(maps["yellow"], line))
        normals = self.normals[:, None]
        step = sample(maps["gray"], line + 3 * normals) - sample(maps["gray"], line - 3 * normals)
        return np.nan_to_num(step)

    def largest(self, offset: np.ndarray) -> float:
        return float(np.linalg.norm(self.moved(offset) - self.table, axis=1).max())


def make_maps(frame: np.ndarray) -> dict:
    image = cv2.GaussianBlur(frame, (3, 3), 0).astype(np.float32)
    gray = image.mean(2)
    yellow = np.clip(np.minimum(image[..., 1], image[..., 2]) - image[..., 0], 0, 90)
    return {"gray": gray, "yellow": yellow, "gray_soft": cv2.GaussianBlur(gray, (0, 0), 3), "yellow_soft": cv2.GaussianBlur(yellow, (0, 0), 5) * 2.5}


def advice(offset: np.ndarray | None, shape: Shape) -> tuple[str, bool]:
    if offset is None:
        return "看不清，请把手和机械臂移开", False
    size = shape.largest(offset)
    if size <= LIMIT_CM:
        return f"可以了（偏差 {size:.1f} cm）", True
    todo = []
    if abs(offset[0]) >= 0.2:
        todo.append(f"往{'机械臂' if offset[0] > 0 else '相机'}推 {abs(offset[0]):.1f} cm")
    if abs(offset[1]) >= 0.2:
        todo.append(f"往画面{'左' if offset[1] > 0 else '右'}推 {abs(offset[1]):.1f} cm")
    if abs(offset[2]) >= 0.7:
        todo.append(f"{'顺' if offset[2] > 0 else '逆'}时针转 {abs(offset[2]):.0f}°")
    return "，".join(todo) or f"再调一点（偏差 {size:.1f} cm）", False


class Layout:
    def __init__(self) -> None:
        with open(os.path.join(REFERENCE, "layout_round1.json")) as file:
            data = json.load(file)
        camera = np.array(data["camera"])
        self.mat = Shape(data["mat"]["points"], data["mat"]["normals"], data["mat"]["height_m"], camera, "mat")
        self.box = Shape(data["box"]["points"], data["box"]["normals"], data["box"]["height_m"], camera, "box")
        self.lines = data["outlines"]
        self.reference = cv2.imread(os.path.join(REFERENCE, "front_round1.png"))
        self.gray = cv2.cvtColor(self.reference, cv2.COLOR_BGR2GRAY)

    def camera_moved(self, frame: np.ndarray) -> bool:
        """比较桌子后面地板上的反光。它不随鼠标垫动，动了就可能是相机动了。"""
        patch = self.gray[14:73, 205:300]
        area = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[0:88, 185:320]
        _, score, _, place = cv2.minMaxLoc(cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED))
        return score > 0.93 and max(abs(place[0] - 20), abs(place[1] - 14)) > 5

    def measure(self, frame: np.ndarray) -> dict:
        maps = make_maps(frame)
        return {"mat": self.mat.locate(maps), "box": self.box.locate(maps), "camera": self.camera_moved(frame)}

    def draw(self, frame: np.ndarray, result: dict | None, blend: bool) -> Image.Image:
        if blend:
            frame = cv2.addWeighted(frame, 0.5, self.reference, 0.5, 0)
        bright = (255 * (frame / 255.0) ** 0.6).astype(np.uint8)  # 调亮，黑色鼠标垫的边才看得清
        big = cv2.resize(bright, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)
        image = Image.new("RGB", (big.shape[1], big.shape[0] + BAR), "black")
        image.paste(Image.fromarray(cv2.cvtColor(big, cv2.COLOR_BGR2RGB)), (0, BAR))
        d = ImageDraw.Draw(image)
        big_font, small = (ImageFont.truetype(FONT, n, index=2) for n in (34, 22))
        ok = {"mat": False, "box": False}
        for row, (key, name) in enumerate((("mat", "鼠标垫"), ("box", "盒子"))):
            text = "…"
            if result:
                text, ok[key] = advice(result[key][0], getattr(self, key))
            d.text((16, 6 + 46 * row), f"{row + 1}. {name}：{text}", font=big_font, fill=GREEN if ok[key] else RED)
        note = "相机好像动了，数字可能不准" if result and result["camera"] else "线 = 参考位置    空格：叠加参考图    按 q 关闭，关掉后再录制"
        d.text((16, 106), note, font=small, fill=RED if result and result["camera"] else GREY)
        for line in self.lines:
            points = [(x * SCALE, y * SCALE + BAR) for x, y in line["points"]]
            d.line(points, fill=GREEN if ok[line["part"]] else "#ffd000", width=2)
        return image


class Reader(threading.Thread):
    """一直读取，只保留最新几帧。"""

    def __init__(self, path: str) -> None:
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise SystemExit("打不开前方摄像头。可能没有插好，或正被别的程序使用。")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frames: deque = deque(maxlen=5)
        self.failed, self.running = False, True

    def run(self) -> None:
        misses = 0
        while self.running and misses < 10:
            ok, frame = self.cap.read()
            misses = 0 if ok else misses + 1
            if ok:
                self.frames.append(frame)
        self.failed = self.running
        self.cap.release()


def check_free(path: str) -> None:
    if not os.path.exists(path):
        raise SystemExit("找不到前方摄像头，检查 USB 线。")
    users = subprocess.run(["fuser", os.path.realpath(path)], capture_output=True, text=True, check=False).stdout.split()
    if users:
        raise SystemExit(f"前方摄像头正被别的程序使用（进程 {' '.join(users)}）。先关掉那个程序，再打开这个窗口。")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file")
    parser.add_argument("--save")
    args = parser.parse_args()
    if args.save and not args.file:
        parser.error("--save 要和 --file 一起用")
    layout = Layout()
    still = None
    if args.file:
        still = cv2.imread(args.file)
        if still is None or still.shape != (480, 640, 3):
            raise SystemExit("读不了这张图片，或尺寸不是 640×480。")
    if args.save:
        result = layout.measure(still)
        layout.draw(still, result, False).save(args.save)
        for key, name in (("mat", "鼠标垫"), ("box", "盒子")):
            offset, share = result[key]
            print(name, None if offset is None else offset.round(2).tolist(), f"看清 {share:.0%}", advice(offset, getattr(layout, key))[0])
        print("相机动了", result["camera"])
        return

    reader = None
    if still is None:
        check_free(os.environ["FRONT_CAM"])
        reader = Reader(os.environ["FRONT_CAM"])
        reader.start()
    root = tk.Tk()
    root.title("layout check")
    root.configure(bg="black")
    view = tk.Label(root, bg="black")
    view.pack()
    state = {"blend": False, "result": None, "open": True, "stop": False, "failed": False}

    def recent() -> np.ndarray | None:
        if still is not None:
            return still
        frames = list(reader.frames)
        return np.mean(frames, 0).round().astype(np.uint8) if frames else None

    def worker() -> None:
        while state["open"]:
            frame = recent()
            if frame is not None:
                state["result"] = layout.measure(frame)
            time.sleep(0.05)

    def close(*_: object) -> None:
        if state["open"]:
            state["open"] = False
            root.destroy()

    def update() -> None:
        if state["stop"]:
            close()
            return
        if reader is not None and reader.failed:
            state["failed"] = True
            close()
            return
        frame = still if still is not None else (reader.frames[-1] if reader.frames else None)
        if frame is not None:
            view.image = ImageTk.PhotoImage(layout.draw(frame, state["result"], state["blend"]))
            view.config(image=view.image)
        root.after(50, update)

    for key in ("q", "<Escape>"):
        root.bind(key, close)
    root.bind("<space>", lambda *_: state.update(blend=not state["blend"]))
    root.protocol("WM_DELETE_WINDOW", close)
    signal.signal(signal.SIGTERM, lambda *_: state.update(stop=True))
    signal.signal(signal.SIGINT, lambda *_: state.update(stop=True))
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        update()
        root.lift()
        root.focus_force()
        root.mainloop()
    finally:
        state["open"] = False
        thread.join(timeout=3)
        if reader is not None:
            reader.running = False
            reader.join(timeout=3)
            print("摄像头已释放", flush=True)
    if state["failed"]:
        raise SystemExit("摄像头没有画面了。可能断开了，或正被别的程序使用。")


if __name__ == "__main__":
    main()
