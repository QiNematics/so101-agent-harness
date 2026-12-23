"""在仿真里画房子。

python run_sim.py              只计算并打印误差
python run_sim.py --view       打开窗口实时观看
python run_sim.py --gif a.gif  保存动画
python run_sim.py --csv a.csv  保存期望轨迹和实际轨迹
"""

import argparse
import csv
import time

import mujoco
import numpy as np

from so101_house.controller import ControlConfig, SafetyStop
from so101_house.draw_house import draw_house, preflight
from so101_house.kinematics import Kinematics
from so101_house.sim_arm import SimArm
from so101_house.trajectory import HouseConfig

Q_START = np.array([0.0, -1.0, 1.0, 1.2, 0.0])


def draw_ink(scene, points):
    """把画过的线加到画面里（仿真只画出笔迹，不算笔和纸的接触力）。"""
    for a, b in zip(points[:-1], points[1:]):
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array([0.85, 0.1, 0.1, 1], np.float32),
        )
        mujoco.mjv_connector(
            g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0009, a + [0, 0, 0.0006], b + [0, 0, 0.0006]
        )
        scene.ngeom += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--gif")
    ap.add_argument("--csv")
    ap.add_argument(
        "--x", type=float, default=HouseConfig.origin_x, help="房子底边离底座的距离 [m]"
    )
    ap.add_argument("--scale", type=float, default=HouseConfig.scale, help="房子边长 [m]")
    ap.add_argument("--speed", type=float, default=HouseConfig.draw_speed, help="画线速度 [m/s]")
    ap.add_argument("--pen", type=float, default=0.03, help="笔尖伸出夹爪的长度 [m]")
    ap.add_argument("--torque", type=float, default=1.0, help="舵机力矩比例，如 0.5")
    ap.add_argument("--glitch", type=float, default=0.0, help="每次读数出现单次跳变的概率")
    a = ap.parse_args()

    house = HouseConfig(origin_x=a.x, scale=a.scale, draw_speed=a.speed)
    ctrl = ControlConfig()
    kin = Kinematics(a.pen)
    try:
        _, sigma, margin = preflight(kin, house, ctrl)
    except SafetyStop as e:
        raise SystemExit(f"预检查没有通过，手臂没有动：{e}")
    print(f"预检查通过：最小奇异值 {sigma:.3f}，离关节限位最少 {np.degrees(margin):.1f} 度")

    arm = SimArm(a.pen, Q_START, ctrl.dt, a.torque, a.glitch)
    ink, rows, frames, tick = [], [], [], 0
    renderer = viewer = None
    if a.gif:
        renderer = mujoco.Renderer(arm.model, 400, 560)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.15, 0, 0.07]
        cam.distance, cam.azimuth, cam.elevation = 0.50, 125, -38
    if a.view:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(arm.model, arm.data)

    def on_step(phase, p_des, drawing):
        nonlocal tick
        tick += 1
        tip = arm.true_tip()
        if drawing:
            rows.append([*p_des, *tip])
            if not ink or np.linalg.norm(tip - ink[-1]) > 0.0015:
                ink.append(tip)
        if renderer and tick % 20 == 0:  # 每 0.4 s 一帧
            renderer.update_scene(arm.data, cam)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            draw_ink(renderer.scene, ink)
            frames.append(renderer.render().copy())
        if viewer:
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                draw_ink(viewer.user_scn, ink)
            viewer.sync()
            time.sleep(ctrl.dt)

    try:
        rejected = draw_house(arm, kin, house, ctrl, on_step)
        print(f"画完了，丢弃异常读数 {rejected} 次")
    except SafetyStop as e:
        print(f"安全停止：{e}")

    if rows:
        err = np.array(rows)
        err = np.linalg.norm(err[:, 3:] - err[:, :3], axis=1) * 1000
        print(f"笔尖误差：平均 {err.mean():.2f} mm，最大 {err.max():.2f} mm")
    print("碰撞：", arm.contacts or "无")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            csv.writer(f).writerows([["x_des", "y_des", "z_des", "x", "y", "z"], *rows])
    if frames:
        from PIL import Image

        ims = [Image.fromarray(f).quantize(96) for f in frames]
        ims[0].save(
            a.gif,
            save_all=True,
            append_images=ims[1:],
            duration=[80] * (len(ims) - 1) + [2500],
            loop=0,
        )
        print(f"已保存 {a.gif}（5 倍速）")


if __name__ == "__main__":
    main()
