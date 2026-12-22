#!/usr/bin/env python3
"""Record wrist and overhead video with LeRobot 0.7.1. No motor or serial access.

Keep each camera in the USB socket used to identify its view. Run from the
project root. Video is H.264 in MP4. CSV times are host frame arrival times
after LeRobot image conversion, relative to a shared monotonic clock.
"""

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from statistics import median
from threading import Event

import av
import cv2
import numpy as np
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

WIDTH, HEIGHT, FPS = 640, 480, 30
TIME_BASE = Fraction(1, 90000)


def capture(camera, view, folder, start, duration, stop):
    """Use one encoder per view. A slow camera cannot block the other."""
    times = []
    next_report = 5
    with (folder / f"{view}.csv").open("x", newline="") as log, av.open(
        str(folder / f"{view}.mp4"), "w"
    ) as video:
        writer = csv.writer(log)
        writer.writerow(["frame", "elapsed_s", "interval_ms"])
        stream = video.add_stream("libx264", rate=FPS)
        stream.width, stream.height = WIDTH, HEIGHT
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = TIME_BASE
        stream.options = {"preset": "veryfast", "tune": "zerolatency", "crf": "19"}
        try:
            while not stop.is_set():
                rgb = camera.async_read(timeout_ms=1200)
                # Avoid assigning a newer frame's timestamp to this frame.
                with camera.frame_lock:
                    if camera.latest_frame is not rgb:
                        continue
                    elapsed = camera.latest_timestamp - start
                if elapsed < 0 or (times and elapsed <= times[-1]):
                    continue
                if elapsed >= duration:
                    break
                if rgb.shape != (HEIGHT, WIDTH, 3):
                    raise RuntimeError(f"{view}: unexpected frame shape {rgb.shape}")
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                frame.time_base = TIME_BASE
                frame.pts = round(elapsed / TIME_BASE)
                for packet in stream.encode(frame):
                    video.mux(packet)
                delta = "" if not times else f"{1000 * (elapsed - times[-1]):.4f}"
                writer.writerow([len(times), f"{elapsed:.7f}", delta])
                times.append(elapsed)
                if elapsed >= next_report:
                    print(f"{view:8} {elapsed:5.1f} s   {len(times)} frames", flush=True)
                    log.flush()
                    next_report += 5
        finally:
            if times:
                for packet in stream.encode():
                    video.mux(packet)
    if not stop.is_set() and len(times) < 2:
        raise RuntimeError(f"{view}: no usable video")
    return np.asarray(times)


def record(cameras, folder, duration):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    print(f"Saving to {folder.resolve()}", flush=True)
    stop = Event()
    times = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        start = time.perf_counter() + 0.25
        tasks = {pool.submit(capture, cam, name, folder, start, duration, stop): name
                 for name, cam in cameras.items()}
        try:
            for task in as_completed(tasks):
                times[tasks[task]] = task.result()
        finally:
            stop.set()
    print("Recording finished. Teleoperation is separate and may still be running.", flush=True)
    return times


def verify(folder, times):
    lines = ["Dual-camera test at 640 x 480, 30 FPS requested, MJPG input, H.264 output"]
    for view in ("wrist", "overhead"):
        t = times[view]
        with av.open(str(folder / f"{view}.mp4")) as video:
            pts = np.array([frame.time for frame in video.decode(video=0)])
        if len(pts) != len(t) or not np.all(np.diff(pts) > 0):
            raise RuntimeError(f"{view}: MP4 frame count or timestamps failed verification")
        dt = np.diff(t) * 1000
        fps = (len(t) - 1) / (t[-1] - t[0])
        lines.append(f"{view}: {len(t)} decoded frames, {fps:.2f} FPS, "
                     f"longest gap {max(dt):.1f} ms, gaps > {2000/FPS:.1f} ms: "
                     f"{int(np.sum(dt > 2000/FPS))}")
    wrist, overhead = times["wrist"], times["overhead"]
    idx = np.searchsorted(overhead, wrist).clip(1, len(overhead) - 1)
    delta = np.minimum(abs(wrist - overhead[idx]), abs(wrist - overhead[idx-1])) * 1000
    lines.append(f"Nearest overhead frame for each wrist frame: median {median(delta):.2f} ms, "
                 f"95th percentile {np.percentile(delta, 95):.2f} ms")
    lines.append("Times measure host arrival only. No robot state, actions or audio recorded.")
    report = "\n".join(lines)
    print(report)
    (folder / "summary.txt").write_text(report + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrist", type=Path, required=True)
    parser.add_argument("--overhead", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=30, choices=range(5, 121), metavar="5-120")
    parser.add_argument("--output", type=Path, default=Path("outputs/camera_test"))
    args = parser.parse_args()
    paths = {"wrist": args.wrist, "overhead": args.overhead}
    if args.wrist.resolve() == args.overhead.resolve():
        parser.error("Choose two separate cameras. Use /dev/v4l/by-path/ for identical serial IDs.")
    for path in paths.values():
        if not path.is_char_device() or not path.resolve().name.startswith("video"):
            parser.error(f"Cannot find video device {path}")
    with ExitStack() as stack:
        cameras = {}
        for view, path in paths.items():
            cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=path, width=WIDTH,
                height=HEIGHT, fps=FPS, fourcc="MJPG", warmup_s=1))
            cam.connect()
            stack.callback(cam.disconnect)
            code = int(cam.videocapture.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little")
            if code != b"MJPG":
                raise RuntimeError(f"{view}: expected MJPG, received {code!r}")
            cameras[view] = cam
            print(f"{view}: {path.resolve()} ready (640 x 480 MJPG)")
        for _ in range(6):
            for cam in cameras.values():
                cam.async_read(timeout_ms=1200)
        input(f"Both cameras ready. Press Enter to record {args.seconds} s, or Ctrl+C to cancel. ")
        print("Recording starts in 3 seconds. Switch back to the teleoperation terminal.", flush=True)
        time.sleep(3)
        folder = args.output / datetime.now().strftime("dual_teleop_%Y%m%d_%H%M%S_%f")
        times = record(cameras, folder, args.seconds)
    verify(folder, times)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Recorder cancelled. Stop teleoperation separately if active.")
    except Exception as exc:
        raise SystemExit(f"Recorder error: {exc}\nCheck the teleoperation terminal separately.")
