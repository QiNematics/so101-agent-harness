"""From joint angles to the ball in the wrist picture, and back to the joint angles that move it there.

One physical model: base, three links, wrist camera on the gripper. Its 18 numbers were fitted by calibrate.py on the
recordings only (model.json). Lengths in cm, angles in degrees, pictures 640 x 480. The ball lies still on the table.
Directions: ahead = away from the base in the direction the arm points; box = across, toward the box; up.
"""

import json
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent / "model.json"
MODEL = {k: np.array(v) for k, v in json.loads(FILE.read_text()).items() if k != "about"} if FILE.exists() else {}
MOVING = [0, 1, 2, 3]  # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex; the roll stays
TILT_COST, DAMPING = 1.0, 0.02


def _angles(q):
    l1, l2, l3, oa, ob, oc, ax, ay, op, h = MODEL["arm"]
    a, b, c, pan = np.radians([q[1] + oa, q[1] + q[2] + ob, q[1] + q[2] + q[3] + oc, q[0] + op])
    return l3, c, pan, ax, ay, l1 * np.sin(a) + l2 * np.cos(b), l1 * np.cos(a) - l2 * np.sin(b) + h


def fingertip(q: np.ndarray) -> np.ndarray:
    """(x, y, height) of the place between the fingers; height 0 = as in a usual recorded grasp."""
    l3, c, pan, ax, ay, reach, up = _angles(q)
    reach, up = reach + l3 * np.cos(c), up - l3 * np.sin(c)
    return np.array([ax + reach * np.cos(pan), ay - reach * np.sin(pan), up])


def local(q: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """table (x, y, up) -> (ahead, box, up)"""
    pan = np.radians(q[0] + MODEL["arm"][8])
    c, s = np.cos(pan), np.sin(pan)
    return np.array([vector[0] * c - vector[1] * s, vector[0] * s + vector[1] * c, vector[2]])


def in_gripper(q: np.ndarray, ball: np.ndarray) -> np.ndarray:
    """The ball at table place (x, y), seen from the place between the fingers: along the fingers, across, third axis."""
    l3, c, pan, ax, ay, reach, up = _angles(q)
    dx, dy = ball[0] - ax, ball[1] - ay
    ahead, side = dx * np.cos(pan) - dy * np.sin(pan) - reach, dx * np.sin(pan) + dy * np.cos(pan)
    third, roll = ahead * np.sin(c) - up * np.cos(c), np.radians(q[4] + 90)
    return np.array([
        ahead * np.cos(c) + up * np.sin(c) - l3, side * np.cos(roll) + third * np.sin(roll), third * np.cos(roll) - side * np.sin(roll),
    ])  # fmt: skip


def turned(v: np.ndarray) -> np.ndarray:
    t = np.linalg.norm(v) + 1e-12
    x, y, z = v / t
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def picture(q: np.ndarray, ball: np.ndarray) -> np.ndarray:
    """Pixel at which the wrist camera sees the ball."""
    cam = MODEL["camera"]
    x = turned(cam[3:6]) @ MODEL["axes"] @ (in_gripper(q, ball) - cam[:3])
    n = x[:2] / max(x[2], 1.0)
    return n * (1 + cam[7] * (n @ n)) * cam[6] * 100 + np.array([320.0, 240.0])


def ball_place(q: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Table place of a ball seen at px."""
    ball = fingertip(q)[:2]
    for _ in range(10):
        slope = np.array([(picture(q, ball + d) - picture(q, ball - d)) / 0.02 for d in np.eye(2) * 0.01]).T
        step = np.linalg.solve(slope, px - picture(q, ball))
        ball = ball + step * min(1.0, 5 / (np.linalg.norm(step) + 1e-9))
    return ball


def toward(q: np.ndarray, seen: np.ndarray, wanted: np.ndarray, up: float, tilt: float = 0.0) -> np.ndarray:
    """Joint angles from which a ball now seen at `seen` is seen at `wanted`, with the fingers `up` cm higher.
    Uses as little turning as possible and prefers to keep the tilt; `tilt` is what earlier steps already added."""
    q, start = np.array(q, float), np.array(q, float)
    ball, height = ball_place(q, np.asarray(seen, float)), fingertip(q)[2] + up

    def errors(p):  # in units of 10 px and 0.2 cm
        return np.r_[(wanted - picture(p, ball)) / 10, (height - fingertip(p)[2]) / 0.2]

    for _ in range(6):
        now = errors(q)
        slope = np.array([(now - errors(q + 0.05 * np.eye(len(q))[j])) / 0.05 for j in MOVING]).T
        turn = q[MOVING] - start[MOVING]
        together = np.array([0, 1.0, 1, 1])
        square = slope.T @ slope + DAMPING * (np.eye(4) + TILT_COST * np.outer(together, together))
        q[MOVING] += np.linalg.solve(square, slope.T @ now - DAMPING * (turn + TILT_COST * together * (together @ turn + tilt)))
    return q


def raised(q: np.ndarray, up: float) -> np.ndarray:
    """A small way straight up over the same place of the table."""
    q = np.array(q, float)
    here = fingertip(q)
    slope = np.array([local(q, fingertip(q + 0.05 * np.eye(len(q))[j]) - here) / 0.05 for j in (1, 2, 3)]).T[[0, 2]]
    square = slope.T @ slope + 1e-4 * (np.eye(3) + 3 * np.ones((3, 3)))
    q[1:4] += np.linalg.solve(square, slope.T @ np.array([0.0, up]))
    return q


def recorded_pose(ball: np.ndarray, poses: np.ndarray) -> np.ndarray:
    """Five joint angles of a grasp at table place `ball`, from the recorded grasps around it (rows: ball x, y, joints)."""
    away = poses[:, :2] - ball
    weight = np.exp(-(np.linalg.norm(away, axis=1) / 3.0) ** 2 / 2)
    x = np.c_[np.ones(len(away)), away]
    square = x.T @ (weight[:, None] * x) + np.diag([1e-6, 0.3, 0.3])
    return np.linalg.solve(square, x.T @ (weight[:, None] * poses[:, 2:]))[0]
