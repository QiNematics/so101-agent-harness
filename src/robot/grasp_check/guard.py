"""The check before the closing, as a machine that turns the policy's action of each tick into the action to send.

No LeRobot, no camera, no printing to the arm: it can be tested alone. One call of `step` per control tick (30 per s).

  WATCH    the policy moves the arm, nothing is changed. When it begins to close, one look at the ball in the wrist picture.
  SETTLE   gripper held open, the arm stands, wait for fresh pictures
  MOVE     one small step toward the place where the ball lies in the recordings
  UP, OVER, ABOVE, DOWN    a finger is in the way, or the ball is too far for small steps: straight up, across above the
           ball, one more look from there, straight down into the pose of the recorded grasps at that place
  CLOSE    the fingers close by themselves, the arm stands
  GRASPED? closed by the policy or by CLOSE: ball or no ball
  RETURN   no ball: open, lift, back to the start pose, new look with the front camera, then the policy starts again
  HOLD     something is not as expected: stand still and say so
"""

import json
from collections import deque
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from .arm import ball_place, fingertip, local, picture, raised, recorded_pose, toward

LINK = json.loads((Path(__file__).resolve().parent / "link.json").read_text()) if (Path(__file__).resolve().parent / "link.json").exists() else {}
FPS = 30
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

# limits of the correction
STEP_CM, DOWN_CM = 0.4, 0.3  # largest single step on the table and downwards
STEP_TICKS, SETTLE_TICKS = 6, 7  # 0.2 s to move (2 cm/s at most), then stand
STEPS, FAR_CM = 9, 3.0  # at most so many steps and so far in all
TURN_MAX, TILT_MAX = 6.0, 8.0  # degrees: one joint in one step; the hand's tilt in all steps together
SHARE = 0.7  # of the estimated distance per step, so that a wrong estimate does not overshoot
# A joint that has not followed a small step: its command creeps on until the joint moves, then stops there. Command minus
# joint, degrees, at most (slow movements in the recordings; shoulder and elbow upwards also stay below the load limit):
CREEP_LOW, CREEP_HIGH = np.array([-1.5, -6.0, -7.0, -4.5, 0.0]), np.array([1.5, 0.5, 3.0, 3.5, 0.0])
CREEP, CREEP_FROM, MOVED = 0.08, 0.2, 0.4  # degrees per tick; joints asked for less are left alone; this share of it is enough
REST_AHEAD = 0.6  # the base is held no further ahead once it moves, so that it does not run on
STILL_CM, STILL_STEPS = 0.1, 3  # less is no movement: does not count as "not getting closer"; so many in a row: small steps end
PICTURES = 3  # fresh wrist pictures per look, the median counts
DONE_PX = (16.0, 16.0)  # as near as this to the recorded place is enough
LOWEST_CM = 0.5  # never deeper than this below the usual height at that place
JOINT_ROOM, LAG_ROOM = 3.0, 3.0  # degrees beyond what the recorded grasps reached
OLD_TICKS = 8  # no new wrist picture for so long: stop
BLIND_TICKS = 12  # ball not seen for so long: stop
LOAD_MAX, LOAD_MORE, LOAD_TICKS = 80.0, 25.0, 3  # percent of the motor's strength; not measured yet, see the guide
DOWN_STEPS = 3  # straight down at the end, if the fingers are still higher than usual
STUCK_STEPS = 3  # so many steps without getting at least 15 % nearer: stop
# over the ball. The ball is 2.7 cm thick; the fingers have to clear about 3 cm more than their height at a grasp
OVER_CM, CLEAR_CM = 4.5, 3.0  # how high it goes, and how high it must really be before it moves across
OVERS = 2  # so many times in one try
UP_PER_TICK, ACROSS_PER_TICK, DOWN_PER_TICK, TURN_PER_TICK = 0.15, 0.15, 0.1, 0.6  # cm, cm, cm, degrees
# On this way the command is led by the measured joints. At P 16 the load is about 4.8 % per degree the command is ahead.
# Out of rest and stretched, the shoulder only starts to go up 7 to 12 degrees ahead (349 lifts in the recordings), and
# the policy's own lifts reach 15. Command minus joint, degrees, first five joints; negative lifts shoulder and elbow:
AHEAD_LOW, AHEAD_HIGH = np.array([-4.0, -13.0, -9.0, -5.0, -4.0]), np.array([4.0, 3.0, 5.0, 5.0, 4.0])
LIFT_LOAD_MAX = 70.0  # percent, shoulder and elbow while they lift; 13 degrees are about 62
GAIN, GAIN_MAX = 0.35, 0.6  # of the error, and degrees, added to the command per tick
NEAR_DEG, THERE_DEG, STUCK_TICKS = 1.2, 0.8, 60  # the next pose of the way; the end of the way; no progress for 2 s: stop
SINKS_ON, HIGHEST_CM = 2.5, 4.9  # degrees, shoulder; cm, no higher across
RAN_AHEAD = 0.5  # degrees: a joint is so far ahead of the way: the way goes twice as fast
REST_LIFT, REST_PER_TICK = 5.0, 0.15  # degrees: it stayed where it was with 2.7 and with 8.8, and sinks from 2.6 on
KNOWN_CM, REACH_CM = 2.5, 8.0  # a recorded grasp at most this far from the ball; the way across at most this long
AGAIN_CM = 0.5  # the second look disagrees by more than this: across once more
BESIDE_CM = 1.3  # so far off may the hand stand up there; the first centimetre of the way down takes it out
RADIUS_PX = 62.0  # the ball in the wrist picture near a grasp
DEEP_PX = 40.0
FINGERS_PX = (((437, 305), (640, 387)), ((442, 100), (640, 60)))  # inner edges of the open fingers there, from the tip on
# after the closing
CLOSE_TICKS, CLOSED_FOR, CLOSING_MAX = 20, 8, 120
BLEND_TICKS = 10  # from the held pose to the policy's plan
# a new try
TRIES, LIFT_CM, HOME_TICKS = 3, 5.0, 75
NEEDED_S = 25.0  # a try from the start pose to the ball in the box; 23 s in 90 % of the held-out recordings (handback.py)


@dataclass
class Trigger:
    """True once, when the commanded gripper starts to close after it was open."""

    wide: float = 8.0
    drop: float = 2.0
    least: int = 6
    top: float = 0.0
    open_ticks: int = 0

    def update(self, command: float) -> bool:
        if command > self.wide:
            self.open_ticks += 1
            self.top = max(self.top, command)
        if self.open_ticks >= self.least and command < self.top - self.drop:
            self.top, self.open_ticks = 0.0, 0
            return True
        return False


def really_closes(coming: np.ndarray, top: float) -> bool:
    """The commands still in the policy's plan: does the gripper go on closing, or was it only a small wobble?"""
    return len(coming) < 8 or min(coming[:20]) < top - 5


def in_the_way(spot: np.ndarray, target: np.ndarray) -> bool:
    """Would the ball run into a finger on its straight way through the wrist picture? Touching one now and moving away
    from it is fine."""
    for tip, end in np.array(FINGERS_PX, float):
        # so deep in the ball: the finger is over it or pressed against it, and the direction says nothing any more
        way = np.linspace(spot, target, 40)
        part = np.clip((way - tip) @ (end - tip) / ((end - tip) @ (end - tip)), 0, 1)
        gap = np.linalg.norm(way - tip - part[:, None] * (end - tip), axis=1)
        if gap[0] < DEEP_PX or gap.min() < min(RADIUS_PX - 5, gap[0] - 5):
            return True
    return False


class Tick:
    """What the arm and the cameras say now. The ball is only searched for when somebody asks."""

    def __init__(self, joints, find, fresh: bool, seconds: float, front=None, coming=lambda: (), load=None, health=None) -> None:
        self.joints = np.array(joints, float)  # measured
        self._find = find  # () -> (x, y) of the named ball in the wrist picture, or None
        self.fresh = fresh  # a wrist picture that was not there at the last tick
        self.seconds = seconds  # since the start of the segment
        self.front = front  # front picture, only passed on to `look`
        self.coming = coming  # () -> gripper commands still in the policy's plan
        self.load = load  # () -> load of the five arm joints in percent, or None
        self.health = health  # () -> supply voltage and temperature of the five arm joints, or None

    @cached_property
    def spot(self) -> tuple[float, float] | None:
        return self._find()


@dataclass
class Guard:
    look: object  # (list of front pictures) -> error text or None; also moves the ring
    restart: object  # the policy forgets its plan and starts from the next picture
    home: np.ndarray  # start pose
    limit_s: float = 90.0
    say: object = print
    note: object = lambda *_, **__: None  # log
    allow: object = None  # with --step: called with a text, returns True when Enter was pressed
    force_over: bool = False  # debugging: go over the ball once, whether needed or not
    link: dict = field(default_factory=lambda: LINK)

    def __post_init__(self) -> None:
        self.low, self.high = np.array(self.link["low_px"]), np.array(self.link["high_px"])
        self.target = np.array(self.link["target_px"])
        self.grasps, self.poses = np.array(self.link["grasps"]), np.array(self.link["poses"])
        self.begin()

    def begin(self) -> None:
        """A new segment."""
        self.tries, self.corrected, self.done = 1, 0, False
        self.reason = ""
        self.over_now = self.force_over
        self._fresh_try()

    def _fresh_try(self) -> None:
        self.state, self.ticks, self.trigger = "WATCH", 0, Trigger()
        self.command: np.ndarray | None = None
        self.stale = self.blind = self.heavy = 0
        self.loads: list = []
        self.usual_load: np.ndarray | None = None
        self.peak_load = np.zeros(5)
        self.blend = self.steps = self.closed = 0
        self.tilted = 0.0  # degrees added by the check
        self.travelled, self.distances, self.spots = np.zeros(2), [], []
        self.lowered = 0  # steps straight down
        self.still, self.before = 0, None  # steps in a row without movement; joints before the last step
        self.overs = self.looks_above = 0
        self.readings: deque = deque(maxlen=CLOSED_FOR)
        self.closing_ticks: int | None = None

    # ---- one tick ----

    def step(self, planned: np.ndarray, now: Tick) -> np.ndarray:
        """planned and the result: the six joint targets, gripper last."""
        planned = np.array(planned, float)
        self.ticks += 1
        self.stale = 0 if now.fresh else self.stale + 1
        if self.state in ("SETTLE", "MOVE", "ABOVE", "DOWN"):
            self.blind = 0 if now.spot is not None else self.blind + 1
        result = getattr(self, f"_{self.state.lower()}")(planned, now)
        self.last = np.array(result, float)
        return self.last

    def _to(self, state: str, **facts) -> None:
        self.note(state, **facts)
        self.state, self.ticks = state, 0

    # ---- the policy moves ----

    def _watch(self, planned, now):
        if self.blend:
            share = self.blend / BLEND_TICKS
            self.blend -= 1
            return share * self.command + (1 - share) * planned
        if self.done:
            return planned
        opened = self.trigger.top
        if self.closing_ticks is None and self.trigger.update(planned[5]) and really_closes(now.coming(), opened):
            inside = now.spot is not None and self.inside(now.spot)
            self.note("closing planned", spot=now.spot, inside=inside, joints=now.joints)
            if inside and self.stale < OLD_TICKS and not self.over_now:
                self.say("腕部画面：球在手指之间，让它合。")
                self.closing_ticks = 0
                return planned
            self.command = np.r_[planned[:5], opened]
            self.say("腕部画面：" + ("画面是旧的" if self.stale >= OLD_TICKS else "看不到球" if now.spot is None else "球的位置是对的，但现在是调试" if inside else "球不在录制时的位置") + "，先不合。")
            self.spots = []
            self._to("SETTLE")
            return self.command
        if self.closing_ticks is not None:
            self.closing_ticks += 1
            if self._closed(planned[5], now):
                return self._judge(planned, now, by_policy=True)
            if self.closing_ticks > CLOSING_MAX:
                self.closing_ticks, self.trigger = None, Trigger()  # it opened again by itself; the next closing is checked again
        return planned

    def _closed(self, command, now) -> bool:
        self.readings.append(now.joints[5])
        still = len(self.readings) == CLOSED_FOR and np.ptp(self.readings) < 0.4
        return still and command < self.link["gripper_held"] - 0.5

    # ---- the check moves ----

    def inside(self, spot) -> bool:
        return bool((np.array(spot) >= self.low).all() and (np.array(spot) <= self.high).all())

    def usual_height(self, place: np.ndarray) -> float:
        away = np.linalg.norm(self.grasps[:, :2] - place, axis=1)
        weight = np.exp(-((away / 2.5) ** 2) / 2) + 1e-9
        return float((weight * self.grasps[:, 2]).sum() / weight.sum())

    def _problem(self, now) -> str | None:
        if self.stale >= OLD_TICKS:
            return "腕部摄像头没有新画面"
        if self.blind >= BLIND_TICKS:
            return "腕部画面里看不到球"
        lag = np.abs(self.command[:5] - now.joints[:5])
        lifts = np.zeros(5, bool)
        if self.state in ("UP", "OVER", "ABOVE", "DOWN"):  # `_follow` keeps the lag within its own limits
            lifts[1:3] = (self.command[:5] < now.joints[:5])[1:3]
        elif (lag > np.array(self.link["lag"])[:5] + LAG_ROOM).any():
            return "手臂没有跟上，可能碰到了东西"
        if now.load is not None:
            load = np.abs(now.load())
            self.peak_load = np.maximum(self.peak_load, load)
            if self.usual_load is None:
                self.loads.append(load)
                if len(self.loads) == 5:
                    self.usual_load = np.median(self.loads, axis=0)
                    self.note("load", usual=self.usual_load)
            usual = self.usual_load if self.usual_load is not None else np.full(5, LOAD_MAX)
            high = np.where(lifts, load > LIFT_LOAD_MAX, (load > LOAD_MAX) | (load > usual + LOAD_MORE))
            if self.state in ("UP", "OVER", "ABOVE", "DOWN") and self.ticks % 5 == 0:
                self.note("load on the way", load=load, ahead=self.command[:5] - now.joints[:5], joints=now.joints)
            self.heavy = self.heavy + 1 if high.any() else 0
            if self.heavy >= LOAD_TICKS:
                self.note("high load", load=load, usual=self.usual_load)
                return "关节的负载突然变大，可能碰到了东西"
        return None

    def _settle(self, _planned, now):
        if problem := self._problem(now):
            return self._stop(problem)
        if self.ticks <= SETTLE_TICKS or not now.fresh or now.spot is None:
            return self.command
        self.spots.append(now.spot)
        if len(self.spots) < PICTURES:
            return self.command
        spot, self.spots = np.median(self.spots, axis=0), []
        error = self.target - spot
        if self.over_now:
            self.over_now = False
            return self._over_ball("调试：强制走一次球上方", spot, now)
        if self.before is not None:
            moved = np.linalg.norm(fingertip(now.joints) - fingertip(self.before))
            self.still = self.still + 1 if moved < STILL_CM else 0
            if self.still:
                self.travelled, self.tilted = self.was
            self.before = None
        # a wrong ball place is judged the same way before and after the steps; after a step it must also be near the middle
        good = self.inside(spot) and (not self.steps or (np.abs(error) <= DONE_PX).all() or spot[0] >= self.target[0] and abs(error[1]) <= DONE_PX[1])
        tip = fingertip(now.joints)
        lower = good and self.steps > 0 and self.lowered < DOWN_STEPS and tip[2] - self.usual_height(tip[:2]) > 0.4
        if not self.still:
            self.distances.append(float(np.hypot(*error)))
        self.note("look", spot=spot, error=error, steps=self.steps, joints=now.joints)
        if good and not lower:
            self.say(f"球到位了（走了 {self.steps} 小步），现在合。")
            self._to("CLOSE", peak_load=self.peak_load)
            return self.command
        if not good and in_the_way(spot, self.target):
            return self._over_ball("手指挡在球和目标之间", spot, now)
        if not good and np.linalg.norm(ball_place(now.joints, spot) - ball_place(now.joints, self.target)) > FAR_CM:
            return self._over_ball("球离得远", spot, now)
        if self.still >= STILL_STEPS:
            return self._over_ball("小步挪不动", spot, now)
        if self.steps >= STEPS:
            return self._over_ball("走满了步数，球还没到位", spot, now)
        if lower:
            self.lowered += 1
            self.distances = []
            return self._plan(spot, np.zeros(2), now)
        if len(self.distances) > STUCK_STEPS and self.distances[-1] > 0.85 * self.distances[-1 - STUCK_STEPS]:
            return self._over_ball("往前挪了，画面里球却没有靠近", spot, now)
        return self._plan(spot, error, now)

    def _plan(self, spot, error, now):
        here = np.array(now.joints)
        if self.target[0] <= spot[0] <= self.high[0]:
            error = np.array([0.0, error[1]])  # deeper between the fingers is no fault
        tip = fingertip(here)
        too_high = tip[2] - self.usual_height(tip[:2])
        up = -min(too_high, DOWN_CM) if too_high > 0.2 else min(max(-too_high - LOWEST_CM, 0.0), DOWN_CM)
        if up < 0 and abs(error[1]) > DONE_PX[1]:
            up = 0.0  # a finger may be above or against the ball: first sideways, then down
        share = SHARE
        for _ in range(4):  # shorter until the fingers move no further than one step
            goal = toward(here, spot, spot + share * error, up, self.tilted)
            shift = local(here, fingertip(goal) - tip)
            if np.linalg.norm(shift[:2]) <= STEP_CM:
                break
            share *= 0.95 * STEP_CM / np.linalg.norm(shift[:2])
        turn = (goal - here)[:5]
        tilt = self.tilted + turn[1:4].sum()
        if not np.isfinite(turn).all() or np.linalg.norm(shift[:2]) > 1.2 * STEP_CM or np.abs(turn).max() > TURN_MAX:
            return self._over_ball("这一步算出来太大", spot, now)
        if np.linalg.norm(self.travelled + shift[:2]) > FAR_CM or abs(tilt) > TILT_MAX:
            return self._over_ball("球离得太远", spot, now)
        if shift[2] + tip[2] < min(self.usual_height(fingertip(goal)[:2]) - LOWEST_CM - 0.2, tip[2] - 0.05):
            return self._again("再往前就会太低", now)
        room = JOINT_ROOM + np.array(self.link["lag"])[:5]
        ends = self.command[:5] + turn
        if (ends < np.array(self.link["joints_low"])[:5] - room).any() or (ends > np.array(self.link["joints_high"])[:5] + room).any():
            return self._over_ball("再往前就超出录制时的姿势", spot, now)
        words = f"第 {self.steps + 1} 步：往前 {shift[0]:+.1f} cm，往盒子 {shift[1]:+.1f} cm，往上 {shift[2]:+.1f} cm"
        self.say(words)
        self.note("step", shift=shift, turn=turn, share=share, start=self.command)
        self.start, self.goal, self.words = self.command.copy(), np.r_[ends, self.command[5]], words
        self.wanted, self.tilt_after, self.asked, self.turn = shift[:2], tilt, False, turn
        self.before, self.was = np.array(now.joints), (self.travelled.copy(), self.tilted)
        self._to("MOVE")
        return self.command

    def _not_yet(self) -> bool:
        """With --step: wait for Enter before this movement."""
        if self.allow is None or self.asked:
            return False
        if self.allow(self.words):
            self.asked, self.ticks = True, 1
            return False
        self.ticks = 0
        return True

    # ---- over the ball ----

    def _over_ball(self, why: str, spot, now):
        """Small steps do not help. Plan the way over the ball; if there is none, open and start again."""
        if self.overs >= OVERS:
            return self._again(why, now)
        self.overs += 1
        if problem := self._aim(spot, now):
            return self._again(f"{why}，{problem}", now)
        here = fingertip(now.joints)
        self.rise = max(self.usual_height(here[:2]) + OVER_CM - here[2], 0.0)
        self._way(self._upward(now.joints[:5], self.rise), now)
        self.words, self.asked = f"{why}。先抬高 {self.rise:.1f} cm", False
        self.say(self.words + "，移到球上方，再放下。")
        self._to("UP", why=why, spot=spot, ball=self.ball, rise=self.rise)
        return self.command

    def _aim(self, spot, now) -> str | None:
        """Where is the ball on the table, and how did the recorded grasps stand there?"""
        try:
            ball = ball_place(now.joints, np.array(spot))
            # from the second look from above on: the mean with the one before, so that a wrong scale does not swing to and fro
            self.ball = (ball + self.ball) / 2 if self.state == "ABOVE" and self.looks_above else ball
            pose = recorded_pose(self.ball, self.poses)
            pose = toward(pose, picture(pose, self.ball), self.target, 0.0)
        except np.linalg.LinAlgError:
            return "算不出球在哪里"
        if not np.isfinite(pose).all() or np.linalg.norm(self.poses[:, :2] - self.ball, axis=1).min() > KNOWN_CM:
            return "球在没有录过的地方"
        low, high = np.array(self.link["joints_low"])[:5] - JOINT_ROOM, np.array(self.link["joints_high"])[:5] + JOINT_ROOM
        if (pose < low).any() or (pose > high).any() or np.linalg.norm(fingertip(pose)[:2] - fingertip(now.joints)[:2]) > REACH_CM:
            return "球离得太远"
        self.way_down = [pose]
        for _ in range(round(OVER_CM / DOWN_PER_TICK)):
            self.way_down.append(raised(self.way_down[-1], DOWN_PER_TICK))
        if abs(fingertip(self.way_down[-1])[2] - fingertip(pose)[2] - OVER_CM) > 0.5:
            return "那里抬不到球上方"
        return None

    @staticmethod
    def _upward(pose, rise: float) -> list:
        way = [np.array(pose, float)]
        for _ in range(max(round(rise / UP_PER_TICK), 1)):
            way.append(raised(way[-1], UP_PER_TICK))
        return way

    def _way(self, poses: list, now) -> None:
        """Poses for the measured joints, one per tick at the fastest."""
        self.way, self.at, self.waiting, self.seen_lift = poses, 0, 0, now.joints[1]
        if now.health is not None:
            self.note("health", **now.health())

    def _follow(self, now) -> bool:
        """Lead the measured joints along the way; the command goes further ahead only as long as they do not follow.
        A joint that broke loose and ran ahead of the way keeps its command: taken back, the arm would sink under its own
        weight and stick again. The way catches up with it instead. True at the end of the way."""
        joints, end = now.joints[:5], len(self.way) - 1
        turn = self.way[min(self.at + 5, end)] - self.way[max(self.at - 5, 0)]
        side = np.where(np.abs(turn) > 0.05, np.sign(turn), 0.0)  # where each joint is going; 0: it rests
        off = self.way[self.at] - joints
        late = np.where(side != 0, side * off, np.abs(off))
        before = self.way[self.at]
        if late.max() < (THERE_DEG if self.at == end else NEAR_DEG):
            self.waiting = 0
            if self.at == end:
                return True
            self.at = min(self.at + (2 if (late < -RAN_AHEAD).any() else 1), end)
        else:
            self.waiting += 1
        wanted = self.way[self.at]
        off = wanted - joints
        ran = (side != 0) & (side * off < 0)
        past = ran & (side * (self.way[end] - joints) <= 0)
        goal = self.command[:5] + np.where(past, 0.0, wanted - before) + np.where(ran, 0.0, np.clip(GAIN * off, -GAIN_MAX, GAIN_MAX))
        sinks = joints[1] - self.seen_lift > 0.05
        self.seen_lift = joints[1]
        if sinks and side[1] > 0:  # the weight carries it on: it only stops when the command is this far above it
            goal[1] = min(goal[1], self.way[end][1] - SINKS_ON)
        self.command = np.r_[np.clip(goal, joints + AHEAD_LOW, joints + AHEAD_HIGH), self.command[5]]
        return False

    def _rest(self, now) -> None:
        """While it waits above the ball: friction carries most of the arm, the shoulder's motor need not push on."""
        spare = now.joints[1] - REST_LIFT - self.command[1]
        if spare > 0:
            self.command[1] += min(spare, REST_PER_TICK)

    def _up(self, _planned, now):
        if problem := self._problem(now):
            return self._stop(problem)
        if self._not_yet():
            return self.command
        tip = fingertip(now.joints)
        if not self._follow(now) and tip[2] < self.usual_height(tip[:2]) + OVER_CM:  # it may break loose and get there early
            return self._stop("抬不起来，可能卡住了") if self.waiting > STUCK_TICKS else self.command
        if tip[2] < self.usual_height(tip[:2]) + CLEAR_CM:
            return self._stop("手没有抬到球上方")
        return self._go_across(now)

    def _no_lower(self, now) -> None:
        """If the hand came up higher than planned, it stays up there until it goes down onto the ball."""
        tip = fingertip(now.joints)
        height = min(tip[2] - self.usual_height(tip[:2]), HIGHEST_CM)
        while fingertip(self.way_down[-1])[2] - fingertip(self.way_down[0])[2] < height and len(self.way_down) < HIGHEST_CM / DOWN_PER_TICK:
            self.way_down.append(raised(self.way_down[-1], DOWN_PER_TICK))

    def _go_across(self, now):
        self._no_lower(now)
        top = self.way_down[-1]
        way = np.linalg.norm(fingertip(top)[:2] - fingertip(now.joints)[:2])
        across = max(round(way / ACROSS_PER_TICK), round(np.abs(top - now.joints[:5]).max() / TURN_PER_TICK), 1) * 1.5
        parts = np.linspace(0, 1, round(across) + 1)
        heights = [fingertip(now.joints[:5] + k * (top - now.joints[:5])) for k in np.linspace(0, 1, 9)]
        if min(h[2] - self.usual_height(h[:2]) for h in heights) < CLEAR_CM - 0.3:
            return self._again("去球上方的路上会太低", now)
        self._way([now.joints[:5] + p * p * (3 - 2 * p) * (top - now.joints[:5]) for p in parts], now)
        self._to("OVER", way=way, ball=self.ball, ticks=across)
        return self.command

    def _over(self, _planned, now):
        if problem := self._problem(now):
            return self._stop(problem)
        if self._follow(now):
            self.spots = []
            self._to("ABOVE")
        elif self.waiting > STUCK_TICKS:
            return self._stop("手臂没有跟上，可能碰到了东西")
        return self.command

    def _above(self, _planned, now):
        if problem := self._problem(now):
            return self._stop(problem)
        self._rest(now)
        if self.ticks <= SETTLE_TICKS or not now.fresh or now.spot is None:
            return self.command
        self.spots.append(now.spot)
        if len(self.spots) < PICTURES:
            return self.command
        spot, self.spots, before = np.median(self.spots, axis=0), [], self.ball
        if problem := self._aim(spot, now):
            return self._again(problem, now)
        self._no_lower(now)
        off = float(np.linalg.norm(self.ball - before))
        self.note("look from above", spot=spot, ball=self.ball, off=off, joints=now.joints)
        self.looks_above += 1
        if off > AGAIN_CM and self.looks_above < 3 or np.linalg.norm(fingertip(self.way_down[-1])[:2] - fingertip(now.joints)[:2]) > BESIDE_CM:
            if self.looks_above >= 3:
                return self._again("从上面看，球的位置一直在变", now)
            return self._go_across(now)
        down = self.way_down[::-1]
        rest = now.joints[:5] - down[0]  # the small difference between the pose above and where it really stands
        self._way([pose + max(1 - n / 10, 0.0) * rest for n, pose in enumerate(down)], now)
        self.words, self.asked = "在球上方了，直着放下", False
        self.say(self.words + "。")
        self._to("DOWN")
        return self.command

    def _down(self, _planned, now):
        if problem := self._problem(now):
            return self._stop(problem)
        if self._not_yet():
            self._rest(now)
            return self.command
        if self._follow(now):
            self.travelled, self.tilted, self.distances, self.steps, self.lowered = np.zeros(2), 0.0, [], 0, 0
            self.still, self.before = 0, None
            self.looks_above, self.spots = 0, []
            self._to("SETTLE")
        elif self.waiting > STUCK_TICKS:
            return self._stop("放不下去，可能碰到了东西")
        return self.command

    # ---- one small step ----

    def _move(self, _planned, now):
        if problem := self._problem(now):
            return self._stop(problem)
        if self._not_yet():
            return self.command
        part = min(self.ticks / STEP_TICKS, 1.0)
        if part < 1.0:
            self.command = self.start + part * (self.goal - self.start)
        elif self.ticks == STEP_TICKS:
            self.command = self.goal.copy()
        if part == 1.0 and not self._creep(now):
            self.steps += 1
            self.corrected += 1
            self.travelled += self.wanted
            self.tilted = self.tilt_after
            self._to("SETTLE")
        return self.command

    def _creep(self, now) -> bool:
        """True while a joint that has not followed is still being asked for more."""
        way = np.sign(self.turn)
        done = (now.joints[:5] - self.before[:5]) * way
        ahead = self.command[:5] - now.joints[:5]
        late = (np.abs(self.turn) >= CREEP_FROM) & (done < MOVED * np.abs(self.turn))
        more = late & np.where(way > 0, ahead < CREEP_HIGH, ahead > CREEP_LOW)
        if self.ticks > STEP_TICKS + 2:  # give it a moment first
            self.command[:5] += CREEP * way * more
        if abs(self.turn[0]) >= CREEP_FROM and not late[0] and ahead[0] * way[0] > REST_AHEAD:
            self.command[0] = now.joints[0] + way[0] * REST_AHEAD
        return bool(more.any())

    def _close(self, _planned, now):
        opened = self.last[5] if self.ticks == 1 else self.opened
        self.opened = opened
        part = min(self.ticks / CLOSE_TICKS, 1.0)
        self.command = np.r_[self.command[:5], opened + part * (self.link["gripper_closed_command"] - opened)]
        if part == 1.0 and self._closed(self.command[5], now):
            return self._judge(self.command, now, by_policy=False)
        if self.ticks > CLOSING_MAX:
            return self._stop("夹爪没有合上")
        return self.command

    def _judge(self, command, now, by_policy: bool):
        reading, empty, held = float(np.median(self.readings)), self.link["gripper_empty"], self.link["gripper_held"]
        place = np.array(now.spot if now.spot is not None else (np.nan, np.nan))
        seen = bool((place >= self.link["grip_low_px"]).all() and (place <= self.link["grip_high_px"]).all())
        has_ball = reading >= held - 0.3 or (reading >= empty and seen)
        self.note("grasped?", reading=reading, spot=now.spot, seen=seen, ball=has_ball, by_policy=by_policy)
        self.closing_ticks = None
        if not has_ball:
            self.command = np.array(command, float)
            return self._again("夹爪合上了，里面没有球", now)
        self.say("夹住了，交回给模型。")
        self.done = True
        if not by_policy:  # its old plan is outdated; from here it sees what it knows: ball held, arm at the grasp
            self.restart()
            self.blend = BLEND_TICKS
            self._to("WATCH")
        return command

    # ---- again ----

    def _again(self, why: str, now):
        self.reason = why
        self.pictures: list = []
        if self.command is None:
            self.command = now.joints.copy()
        self.say(f"{why}。张开、抬起来，回到起始姿势。")
        self._to("OPEN", why=why, tries=self.tries)
        self.start = self.command.copy()
        return self.command

    def _open(self, _planned, _now):
        wide = max(self.start[5], 20.0)
        self.command = np.r_[self.start[:5], self.start[5] + min(self.ticks / 12, 1.0) * (wide - self.start[5])]
        if self.ticks >= 18:
            self._to("LIFT")
        return self.command

    def _lift(self, _planned, now):
        """Straight up, by shoulder and elbow; the hand keeps its tilt as far as possible."""
        if self.ticks == 1:
            self._way(self._upward(now.joints[:5], LIFT_CM), now)
        if self._follow(now) or self.waiting > STUCK_TICKS:  # the way home also leads up
            self.start = self.command.copy()
            self._to("HOME")
        return self.command

    def _home(self, _planned, now):
        part = min(self.ticks / HOME_TICKS, 1.0)
        smooth = part * part * (3 - 2 * part)
        self.command = self.start + smooth * (self.home - self.start)
        if part < 1.0 or self.ticks < HOME_TICKS + 10:
            return self.command
        if np.abs(now.joints[:5] - self.home[:5]).max() > 8:
            return self._stop("没能回到起始姿势")
        if self.tries >= TRIES:
            return self._stop(f"试了 {TRIES} 次，都没夹住，不再试了")
        if now.seconds + NEEDED_S > self.limit_s:
            return self._stop("没夹住，剩下的时间不够再试一次")
        self._to("LOOK")
        return self.command

    def _look(self, _planned, now):
        if now.front is not None and not any(now.front is p for p in self.pictures):
            self.pictures.append(now.front)
        if len(self.pictures) < 15:
            return self.command if self.ticks < 90 else self._stop("前方摄像头没有新画面")
        if problem := self.look(self.pictures):
            return self._stop(f"重新看球：{problem}")
        self.tries += 1
        self.say(f"第 {self.tries} 次夹同一个球。")
        self.note("again", tries=self.tries)
        command = self.command
        self._fresh_try()
        self.restart()
        self.command, self.blend = command, BLEND_TICKS
        return command

    def _hold(self, _planned, _now):
        return self.command

    def _stop(self, why):
        if self.state != "HOLD":
            self.reason = why
            self.say(f"停住了：{why}。手臂停在原处，有力。输入 /reset 让它回来。")
            self._to("HOLD", why=why)
        return self.command
