"""每一种返回结果都至少有一个测试。只用标准库，pytest 也能跑。"""

import json
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from agent.interfaces import SkillRefused, SkillStopped  # noqa: E402
from agent.results import Color, Place, Reason, Status  # noqa: E402
from agent.tools import BallTools, Config  # noqa: E402
from tests.agent.fakes import FAR, HOME, FakeArm, FakeCamera, FakeClock, FakeSkill  # noqa: E402

SEEN = set()  # 测试中出现过的 (status, reason)


class Case(unittest.TestCase):
    def build(self, arm=None, camera=None, skill=None, **config):
        self.arm, self.camera = arm or FakeArm(), camera or FakeCamera()
        self.skill, self.clock = skill or FakeSkill(lambda: None), FakeClock()
        self.tools = BallTools(
            self.arm, self.camera, self.skill, Config(**config), clock=self.clock
        )
        return self.tools

    def check(self, result, status, reason=None):
        self.assertEqual((result.status, result.reason), (status, reason), result.detail)
        SEEN.add((result.status, result.reason))
        json.dumps(result.to_dict())  # 每个结果都能写进日志
        if status is Status.REJECTED:
            self.assertEqual(self.arm.sent, [], "被拒绝的调用不能让手臂动")
        return result

    def grip(self, value):
        return lambda: setattr(self.arm, "holding", value)

    def put(self, **places):
        return lambda: self.camera.put(**places)


class Observe(Case):
    def test_ok(self):
        self.build(camera=FakeCamera(blue="in_box"))
        r = self.check(self.tools.observe(), Status.OK)
        self.assertEqual(r.scene[Color.BLUE], Place.IN_BOX)
        self.assertEqual(self.arm.sent, [])

    def test_missing_color_is_unknown(self):
        self.build()
        del self.camera.scene[Color.PINK]
        self.assertEqual(self.tools.observe().scene[Color.PINK], Place.UNKNOWN)

    def test_camera_fault(self):
        self.build().camera.error = "相机掉线"
        self.check(self.tools.observe(), Status.FAILED, Reason.HARDWARE_ERROR)


class PickPreconditions(Case):
    def test_rejected(self):
        cases = [
            (Reason.INVALID_ARGUMENT, "red", {}),
            (Reason.GRIPPER_NOT_EMPTY, "blue", dict(arm=FakeArm(holding=True))),
            (Reason.NOT_AT_HOME, "blue", dict(arm=FakeArm(joints=FAR))),
            (Reason.ALREADY_IN_BOX, "blue", dict(camera=FakeCamera(blue="in_box"))),
            (Reason.BALL_NOT_SEEN, "blue", dict(camera=FakeCamera(blue="unknown"))),
        ]
        for reason, color, setup in cases:
            with self.subTest(reason.value):
                self.build(**setup)
                self.check(self.tools.pick_and_place(color), Status.REJECTED, reason)
                self.assertEqual(self.skill.started, [])

    def test_skill_may_refuse_without_locking(self):
        self.build().skill.refusal = "两个球太近"
        self.check(self.tools.pick_and_place("blue"), Status.REJECTED, Reason.NOT_PICKABLE)
        self.assertEqual(self.arm.holds, 0)
        self.skill.refusal = None
        self.assertIsNot(self.tools.pick_and_place("blue").reason, Reason.STOPPED)

    def test_refusals_keep_their_reason(self):
        for reason in (Reason.OUT_OF_RANGE, Reason.TOO_CLOSE):
            self.build().skill.start = mock.Mock(side_effect=SkillRefused("看过画面", reason))
            self.check(self.tools.pick_and_place("blue"), Status.REJECTED, reason)

    def test_the_skill_explains_a_miss_but_the_camera_decides(self):
        for reason in (Reason.NOT_ALIGNED, Reason.AT_LIMIT, Reason.STUCK):
            self.build().skill.failure = reason, "说明"
            self.check(self.tools.pick_and_place("blue"), Status.FAILED, reason)
            self.assertEqual(self.arm.holds, 0)
            self.assertIsNot(self.tools.go_home().reason, Reason.STOPPED)
        self.build(skill=FakeSkill(self.put(blue="in_box"))).skill.failure = Reason.NOT_GRASPED, "说明"
        self.check(self.tools.pick_and_place("blue"), Status.OK)

    def test_a_stopped_check_holds_and_locks(self):
        def heavy():
            raise SkillStopped("负载突然变大")

        self.build(skill=FakeSkill(heavy))
        self.check(self.tools.pick_and_place("blue"), Status.FAILED, Reason.CHECK_STOPPED)
        self.assertEqual(self.arm.holds, 1)
        self.assertIs(self.tools.go_home().reason, Reason.STOPPED)

    def test_refusing_after_the_start_is_a_skill_error(self):
        def late():
            raise SkillRefused("太晚了")

        self.build(skill=FakeSkill(lambda: None, late))
        r = self.tools.pick_and_place("blue")
        self.assertEqual((r.status, r.reason), (Status.FAILED, Reason.SKILL_ERROR))
        self.assertEqual(self.arm.holds, 1)

    def test_fault_before_moving_does_not_lock(self):
        self.build().arm.read_error = "舵机没有回应"
        self.check(
            self.tools.pick_and_place("blue"), Status.REJECTED, Reason.HARDWARE_ERROR
        )
        self.arm.read_error = None
        self.assertIsNot(self.tools.pick_and_place("blue").reason, Reason.STOPPED)


class PickOutcomes(Case):
    def pick(self, *script, status, reason=None, **setup):
        self.build(skill=FakeSkill(*script), **setup)
        return self.check(self.tools.pick_and_place("blue"), status, reason)

    def test_ok(self):
        r = self.pick(self.grip(True), self.grip(False), self.put(blue="in_box"), status=Status.OK)
        self.assertEqual(r.scene[Color.BLUE], Place.IN_BOX)
        self.assertEqual(self.skill.started, [Color.BLUE])

    def test_not_grasped(self):
        self.pick(lambda: None, status=Status.FAILED, reason=Reason.NOT_GRASPED)

    def test_dropped(self):
        self.pick(
            self.grip(True), self.grip(False), status=Status.FAILED, reason=Reason.DROPPED
        )

    def test_wrong_ball(self):
        self.pick(
            self.grip(True),
            self.grip(False),
            self.put(green="in_box"),
            status=Status.FAILED,
            reason=Reason.WRONG_BALL,
        )

    def test_ball_already_in_box_is_not_a_wrong_ball(self):
        self.pick(self.put(blue="in_box"), camera=FakeCamera(green="in_box"), status=Status.OK)

    def test_cannot_see_result(self):
        self.pick(
            self.put(blue="unknown"), status=Status.UNCERTAIN, reason=Reason.RESULT_UNCLEAR
        )

    def test_ball_held_over_box_is_not_success(self):
        self.pick(
            self.grip(True),
            self.put(blue="in_box"),
            status=Status.UNCERTAIN,
            reason=Reason.RESULT_UNCLEAR,
        )

    def test_camera_lost_after_motion(self):
        self.pick(
            lambda: setattr(self.camera, "error", "相机掉线"),
            status=Status.UNCERTAIN,
            reason=Reason.HARDWARE_ERROR,
        )


class PickInterrupted(Case):
    def test_timeout_holds_but_does_not_lock(self):
        self.build(skill=FakeSkill(endless=True))
        r = self.check(self.tools.pick_and_place("blue"), Status.FAILED, Reason.TIMEOUT)
        self.assertAlmostEqual(r.seconds, 60, delta=0.1)
        self.assertEqual(self.arm.holds, 1)
        self.check(self.tools.go_home(), Status.OK)

    def test_slow_thinking_counts_and_is_not_sent(self):
        self.build(skill=FakeSkill(lambda: self.clock.sleep(100)))
        self.check(self.tools.pick_and_place("blue"), Status.FAILED, Reason.TIMEOUT)
        self.assertEqual(self.arm.sent, [])

    def test_faults_hold_and_lock(self):
        def crash():
            raise ValueError("模型输出不对")

        def lose_servo():
            self.arm.send_error = "舵机没有回应"

        for script, reason in [(lose_servo, Reason.HARDWARE_ERROR), (crash, Reason.SKILL_ERROR)]:
            with self.subTest(reason.value):
                self.build(skill=FakeSkill(lambda: None, script))
                self.check(self.tools.pick_and_place("blue"), Status.FAILED, reason)
                self.assertEqual(self.arm.holds, 1)
                sent = len(self.arm.sent)
                self.assertIs(self.tools.go_home().reason, Reason.STOPPED)
                self.assertEqual(len(self.arm.sent), sent)

    def test_hold_failure_is_reported(self):
        self.build(skill=FakeSkill(endless=True)).arm.hold_error = "串口断了"
        r = self.check(
            self.tools.pick_and_place("blue"), Status.FAILED, Reason.HARDWARE_ERROR
        )
        self.assertIn("断电", r.detail)
        self.assertIs(self.tools.go_home().reason, Reason.STOPPED)

    def test_ctrl_c_holds_and_still_exits(self):
        def ctrl_c():
            raise KeyboardInterrupt

        self.build(skill=FakeSkill(ctrl_c))
        with self.assertRaises(KeyboardInterrupt):
            self.tools.pick_and_place("blue")
        self.assertEqual(self.arm.holds, 1)
        self.check(self.tools.observe(), Status.OK)  # 硬件占用已经释放


class GoHome(Case):
    def test_ok_and_gripper_untouched(self):
        self.build(arm=FakeArm(joints=FAR, holding=True))
        r = self.check(self.tools.go_home(), Status.OK)
        self.assertEqual(self.arm.joints, HOME)
        self.assertEqual({a.gripper for a in self.arm.sent}, {None})
        self.assertLess(r.seconds, 5)

    def test_closes_the_gripper_only_after_arriving(self):
        self.build(arm=FakeArm(joints=FAR), home_gripper=0.0)
        self.check(self.tools.go_home(), Status.OK)
        closing = [a for a in self.arm.sent if a.gripper is not None]
        self.assertEqual(self.arm.sent[-len(closing) :], closing)
        self.assertEqual({(a.joints, a.gripper) for a in closing}, {(HOME, 0.0)})

    def test_speed_limit(self):
        self.build(arm=FakeArm(joints=FAR))
        self.tools.go_home()
        path = [FAR, *(a.joints for a in self.arm.sent)]
        step = max(abs(x - y) for a, b in zip(path, path[1:]) for x, y in zip(a, b))
        self.assertLessEqual(step, 1.0 + 1e-9)  # 30 度/秒，每秒 30 拍

    def test_blocked_arm_stops_early_and_locks(self):
        self.build(arm=FakeArm(joints=FAR)).arm.stuck = True
        r = self.check(self.tools.go_home(), Status.FAILED, Reason.HARDWARE_ERROR)
        self.assertLess(r.seconds, 1)
        self.assertEqual(self.arm.holds, 1)
        self.assertIs(self.tools.go_home().reason, Reason.STOPPED)

    def test_timeout(self):
        self.build(arm=FakeArm(joints=FAR), home_timeout=0.5)
        self.check(self.tools.go_home(), Status.FAILED, Reason.TIMEOUT)

    def test_arm_not_readable(self):
        self.build().arm.read_error = "舵机没有回应"
        self.check(self.tools.go_home(), Status.REJECTED, Reason.HARDWARE_ERROR)


class Stop(Case):
    def test_locks_until_a_person_unlocks(self):
        self.build()
        self.check(self.tools.stop(), Status.OK)
        self.assertEqual(self.arm.holds, 1)
        self.check(self.tools.pick_and_place("blue"), Status.REJECTED, Reason.STOPPED)
        self.check(self.tools.go_home(), Status.REJECTED, Reason.STOPPED)
        self.check(self.tools.observe(), Status.OK)
        self.tools.unlock()
        self.check(self.tools.go_home(), Status.OK)

    def test_hold_failure(self):
        self.build().arm.hold_error = "串口断了"
        r = self.check(self.tools.stop(), Status.FAILED, Reason.HARDWARE_ERROR)
        self.assertIn("断电", r.detail)

    def run_skill_blocked_in(self, stop_timeout):
        """另一个线程在执行技能，并停在一次 next() 里，直到测试放行。"""
        self.inside, self.go_on = threading.Event(), threading.Event()

        def wait():
            self.inside.set()
            self.go_on.wait(5)

        self.build(skill=FakeSkill(wait, endless=True), stop_timeout=stop_timeout)
        self.results = []
        worker = threading.Thread(
            target=lambda: self.results.append(self.tools.pick_and_place("blue"))
        )
        worker.start()
        self.addCleanup(worker.join, 5)
        self.addCleanup(self.go_on.set)
        self.assertTrue(self.inside.wait(5))
        return worker

    def test_stop_from_another_thread(self):
        worker = self.run_skill_blocked_in(stop_timeout=5)
        self.assertIs(self.tools.observe().reason, Reason.BUSY)
        with self.assertRaises(RuntimeError):
            self.tools.unlock()
        stopper = threading.Thread(target=lambda: self.results.append(self.tools.stop()))
        stopper.start()
        while not self.tools._stopped.is_set():
            pass
        self.go_on.set()
        worker.join(5)
        stopper.join(5)
        by_tool = {r.tool: r for r in self.results}
        self.check(by_tool["pick_and_place"], Status.FAILED, Reason.STOPPED)
        self.check(by_tool["stop"], Status.OK)
        self.assertEqual(self.arm.sent, [])  # 停止之后一个目标也没有再发

    def test_stop_admits_when_it_cannot_confirm(self):
        self.run_skill_blocked_in(stop_timeout=0.05)
        self.check(self.tools.go_home(), Status.REJECTED, Reason.BUSY)
        r = self.check(self.tools.stop(), Status.FAILED, Reason.TIMEOUT)
        self.assertIn("断电", r.detail)
        self.assertEqual(self.arm.holds, 0)  # 没有和动作线程抢串口


class HomePath(Case):
    def test_far_away_raises_the_arm_before_turning(self):
        self.build(arm=FakeArm(joints=(-45.0, 70.0, -20.0, 40.0, -89.5)))
        self.check(self.tools.go_home(), Status.OK)
        path = [a.joints for a in self.arm.sent]
        turned = next(i for i, j in enumerate(path) if j[0] != -45.0)
        self.assertLessEqual(path[turned - 1][1], Config().raise_lift)
        self.assertEqual(path[-1], HOME)
        self.assertLessEqual(
            max(abs(a - b) for p, q in zip(path, path[1:]) for a, b in zip(p, q)), 1.001
        )

    def test_a_joint_that_sticks_gets_a_little_more(self):
        """肩关节停在离 home 8.5 度的地方，目标再领先 2 度才动。"""
        arm = FakeArm(joints=(HOME[0], HOME[1] + 8.5, *HOME[2:]))

        def send(action):
            arm.sent.append(action)
            if arm.joints[1] - action.joints[1] > 10.5:
                arm.joints = (HOME[0], action.joints[1] + 5, *HOME[2:])

        arm.send = send
        self.build(arm=arm, home_tolerance=8.0)
        self.check(self.tools.go_home(), Status.OK)
        self.assertGreaterEqual(min(a.joints[1] for a in arm.sent), HOME[1] - 4.0)

    def test_comes_down_only_above_home(self):
        """指尖不能贴着垫子滑回来：先到 home 正上方，再放低。起点是 is_done 判断收完时的真实姿势。"""
        self.build(arm=FakeArm(joints=(-6.0, 13.0, -17.0, 42.0, -89.0)))
        self.check(self.tools.go_home(), Status.OK)
        path = [a.joints for a in self.arm.sent]
        above = tuple(h + d for h, d in zip(HOME, Config().above_home))
        self.assertIn(above, path)
        self.assertLess(max(j[1] for j in path[: path.index(above)]), 14.0)  # 到上方以前，肩关节一直抬着
        self.assertEqual(path[-1], HOME)

    def test_near_home_goes_straight(self):
        self.build(arm=FakeArm(joints=(3.0, 33.0, 2.0, 60.0, -89.5)))
        self.check(self.tools.go_home(), Status.OK)
        self.assertGreaterEqual(min(a.joints[1] for a in self.arm.sent), HOME[1])


class ZCoverage(unittest.TestCase):
    """按名字排在最后运行：所有固定的原因都真的出现过。"""

    def test_every_reason_was_returned(self):
        self.assertEqual({r for _, r in SEEN} - {None}, set(Reason))
        self.assertEqual({s for s, _ in SEEN}, set(Status))


if __name__ == "__main__":
    unittest.main()
