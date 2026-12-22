#!/usr/bin/env python3
"""Record the wrist camera only. No robot connection or motor commands."""

import argparse
import csv
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import av
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

WIDTH, HEIGHT, FPS = 640, 480, 30
DURATION = 30
TIME_BASE = Fraction(1, 90000)
OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "camera_test"


def record(camera, folder):
    """Preserve host frame arrival timing even when capture falls below 30 fps."""
    folder.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("wrist_%Y%m%d_%H%M%S_%f")
    video = folder / f"{name}.mp4"
    log = folder / f"{name}.csv"
    start = previous = None
    count, longest, gaps, next_report = 0, 0.0, 0, 5
    status = "Complete"

    with log.open("x", newline="") as file, av.open(str(video), mode="w") as out:
        writer = csv.writer(file)
        writer.writerow(["frame", "elapsed_s", "interval_ms"])
        stream = out.add_stream("libx264", rate=FPS)
        stream.width, stream.height = WIDTH, HEIGHT
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = TIME_BASE
        stream.options = {"preset": "veryfast", "crf": "19", "tune": "zerolatency"}
        last_pts = -1
        print("Recording for 30 seconds. Keep the teleoperation terminal focused.", flush=True)
        try:
            while True:
                rgb = camera.async_read(timeout_ms=1000)
                now = time.perf_counter()
                if start is None:
                    start = now
                elapsed = now - start
                if elapsed >= DURATION:
                    break
                if rgb.shape != (HEIGHT, WIDTH, 3):
                    raise ValueError(f"Unexpected image shape {rgb.shape}")
                delta = 0.0 if previous is None else now - previous
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                frame.time_base = TIME_BASE
                frame.pts = max(last_pts + 1, round(elapsed / TIME_BASE))
                last_pts = frame.pts
                for packet in stream.encode(frame):
                    out.mux(packet)
                writer.writerow([count, f"{elapsed:.6f}", f"{delta*1000:.3f}" if count else ""])
                count += 1
                longest = max(longest, delta)
                gaps += int(delta > 2 / FPS)
                previous = now
                if elapsed >= next_report:
                    print(f"{elapsed:.1f} s   {count} frames", flush=True)
                    next_report += 5
        except KeyboardInterrupt:
            status = "Stopped early"
        except (TimeoutError, RuntimeError) as error:
            status = f"Camera interrupted ({error})"
        finally:
            if count:
                for packet in stream.encode():
                    out.mux(packet)

    if not count:
        raise SystemExit("No frames recorded. Check the camera connection.")
    measured = (count - 1) / (previous - start) if count > 1 and previous > start else 0
    print(f"{status}. {count} frames, {measured:.2f} effective fps")
    print(f"Longest interval {longest*1000:.1f} ms, intervals over {2000/FPS:.1f} ms: {gaps}")
    print(f"Video: {video}\nTiming: {log}")
    if status != "Complete":
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", required=True, type=Path,
                        help="Wrist video capture device, preferably /dev/v4l/by-id/...-video-index0")
    args = parser.parse_args()
    if not args.camera.is_char_device():
        parser.error(f"Camera device missing: {args.camera}")
    camera = OpenCVCamera(OpenCVCameraConfig(
        index_or_path=args.camera, width=WIDTH, height=HEIGHT, fps=FPS
    ))
    print(f"Opening {args.camera} ({args.camera.resolve()})")
    camera.connect()
    try:
        input("Camera ready. Press Enter to start the recording, or Ctrl+C to cancel. ")
        record(camera, OUTPUT)
    except KeyboardInterrupt:
        print("\nCancelled.")
    finally:
        camera.disconnect()


if __name__ == "__main__":
    main()
