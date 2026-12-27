"""把一次真机运行做成演示视频（mp4）和给 README 用的动图（gif）。不碰手臂、相机和显卡。

用法：make_demo.py <运行文件夹> <输出名字，不带后缀>
只用固定相机的画面：腕部相机有几秒会拍到房间。时间按记录里的来，大模型想的时候画面停住，没有剪掉。
"""

import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BAR = 96  # 像素；下面写字的地方


def captions(run: Path) -> tuple[str, list[tuple[float, str]]]:
    """人的指令，和（什么时候，大模型说了什么）。"""
    order, said = "", []
    for text in (run / "log.jsonl").read_text().splitlines():
        x = json.loads(text)
        order = x.get("order", order)
        if x.get("llm"):
            said.append((x["time"], x["llm"]))
    return order, said


def wrap(draw, text, font, width):
    lines = [""]
    for word in text.split():
        if draw.textlength(f"{lines[-1]} {word}", font=font) > width and lines[-1]:
            lines.append("")
        lines[-1] = f"{lines[-1]} {word}".strip()
    return lines


def pictures(run: Path, speed: float, fps: int):
    order, said = captions(run)
    stamps = np.load(run / "targets.npz")["time"]
    video = cv2.VideoCapture(str(run / "video.mp4"))
    font, small = ImageFont.truetype(FONT, 15), ImageFont.truetype(FONT, 13)
    k, frame = -1, None
    for t in np.arange(stamps[0], max(stamps[-1], said[-1][0]) + 3 * speed, speed / fps):
        while k + 1 < len(stamps) and (k < 0 or stamps[k + 1] <= t):
            good, new = video.read()
            k += 1
            if good:
                frame = new[:, :640]
        page = Image.new("RGB", (640, 480 + BAR), (18, 18, 18))
        page.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        draw = ImageDraw.Draw(page)
        draw.text((10, 486), f"Person: {order}", font=font, fill=(255, 220, 120))
        now = [text for when, text in said if when <= t]
        for i, line in enumerate(wrap(draw, f"Planner: {now[-1]}" if now else "", small, 620)[:3]):
            draw.text((10, 512 + 19 * i), line, font=small, fill=(235, 235, 235))
        draw.text((600, 8), f"{speed:g}x", font=font, fill=(255, 255, 255))
        yield page


def main() -> None:
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    with av.open(str(out.with_suffix(".mp4")), "w", options={"movflags": "+faststart"}) as file:
        stream = file.add_stream("libx264", rate=30, options={"crf": "24"})
        stream.width, stream.height, stream.pix_fmt = 640, 480 + BAR, "yuv420p"
        for page in pictures(run, 2, 30):
            file.mux(stream.encode(av.VideoFrame.from_image(page)))
        file.mux(stream.encode())
    small = [p.resize((480, (480 + BAR) * 3 // 4), Image.LANCZOS) for p in pictures(run, 6, 8)]
    pixels = np.concatenate([np.asarray(p).reshape(-1, 3)[::97] for p in small])
    bright = pixels[np.ptp(pixels.astype(int), axis=1) > 60]  # 球的颜色只占很少的像素，不加重就会被并掉
    pixels = np.concatenate([pixels, np.repeat(bright, max(1, len(pixels) // max(1, len(bright))), axis=0)])
    palette = Image.fromarray(pixels[: len(pixels) // 100 * 100].reshape(-1, 100, 3)).quantize(128)
    small = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in small]
    small[0].save(out.with_suffix(".gif"), save_all=True, append_images=small[1:], duration=125, loop=0, optimize=True)


if __name__ == "__main__":
    main()
