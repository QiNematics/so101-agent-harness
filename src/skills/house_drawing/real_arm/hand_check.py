"""手动核对（扭矩关闭，程序不会让手臂动）。

窗口里的模型会实时跟随你手里的手臂。先看方向对不对，再用指尖点桌面 5 个位置。
"""

import json, sys, time, threading
from pathlib import Path
import mujoco, numpy as np
from mujoco import viewer as mjv
from arm import RealArm
from paths import LOGS
from geometry import Geometry, gripper_angle

POINTS = [
    "正前方近处（离底座前沿约 12 cm）",
    "正前方中间（约 18 cm）",
    "正前方远处（约 24 cm）",
    "左前方（从底座后面往前看的左边）",
    "右前方",
]


def main():
    a = RealArm()
    if any(a.torque_flags()):
        sys.exit("有舵机的扭矩开着，先不做。请先查明原因。")
    geo, lock, state, stop = Geometry(0.0), threading.Lock(), {}, threading.Event()
    show = Geometry(0.0)

    def poll():
        while not stop.is_set():
            with lock:
                qs = np.array([a.read() for _ in range(5)])
                try:
                    g = a.gripper_ticks()
                except RuntimeError:
                    continue
            if np.isfinite(qs).all(1).sum() >= 3:
                state["q"], state["g"] = (
                    np.nanmedian(qs, axis=0),
                    gripper_angle(g, a.grip_limits, show.m),
                )
            time.sleep(0.02)

    threading.Thread(target=poll, daemon=True).start()
    v = mjv.launch_passive(show.m, show.d, show_left_ui=False, show_right_ui=False)
    v.cam.lookat[:] = [0.12, 0, 0.1]
    v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.8, 0, -25  # 从后面往前看

    def draw():
        while not stop.is_set() and v.is_running():
            if "q" in state:
                with v.lock():
                    show.d.qpos[show.qadr], show.d.qpos[show.gadr] = state["q"], state["g"]
                    mujoco.mj_kinematics(show.m, show.d)
                v.sync()
            time.sleep(0.03)

    threading.Thread(target=draw, daemon=True).start()

    print("\n扭矩是关的，请一直用手扶着手臂，别让它掉下来。")
    print("第 1 步：依次把 5 个关节各动一点，看窗口里的模型是不是朝同一个方向、动得差不多。")
    ans = input("都一致输入 y；不一致就写哪个关节不对，然后回车：").strip()
    out = {"match": ans, "touch": []}
    print("\n第 2 步：夹爪合拢、尽量竖直朝下，用指尖轻轻点桌面。每点好一个位置，保持不动，按回车。")
    for name in POINTS:
        input(f"  {name}，点好后回车：")
        qs = []
        for _ in range(10):
            qs.append(state["q"])
            time.sleep(0.05)
        q = np.median(qs, axis=0)
        p = geo.lowest(q, state["g"], only=("gripper", "moving_jaw_so101_v1"))
        out["touch"].append(
            {
                "name": name,
                "q": q.tolist(),
                "grip": float(state["g"]),
                "tip": p.tolist(),
                "moved": float(np.ptp(qs, axis=0).max()),
            }
        )
        print(
            f"    模型算出的指尖位置 x={p[0] * 1000:.0f} y={p[1] * 1000:.0f} z={p[2] * 1000:.0f} mm"
        )
    (LOGS / "hand_check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    input("\n已保存。请把手臂放回能自己撑稳的姿势，再按回车结束：")
    stop.set()
    time.sleep(0.2)
    v.close()
    a.close()


if __name__ == "__main__":
    main()
