"""假的时钟、手臂、相机和技能。不导入任何串口或相机库。"""

from agent.interfaces import Action, ArmState, HardwareFault, SkillRefused
from agent.results import Color, Place
from agent.tools import Config

HOME = Config().home
FAR = (40.0, 60.0, -20.0, 30.0, -89.5)


class FakeClock:
    """时间只在 sleep 时前进，所以 60 秒的超时测试瞬间就能跑完。"""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeArm:
    def __init__(self, joints=HOME, holding=False):
        self.joints, self.holding = joints, holding
        self.sent, self.holds = [], 0
        self.stuck = False  # 目标收到了，但关节不动
        self.read_error = self.send_error = self.hold_error = None

    def read(self):
        if self.read_error:
            raise HardwareFault(self.read_error)
        return ArmState(self.joints, self.holding)

    def send(self, action):
        if self.send_error:
            raise HardwareFault(self.send_error)
        self.sent.append(action)
        if not self.stuck:
            self.joints = action.joints

    def hold(self):
        if self.hold_error:
            raise HardwareFault(self.hold_error)
        self.holds += 1


class FakeCamera:
    def __init__(self, **places):
        self.scene = {c: Place.ON_MAT for c in Color}
        self.put(**places)
        self.error = None

    def put(self, **places):
        self.scene |= {Color(c): Place(p) for c, p in places.items()}

    def look(self):
        if self.error:
            raise HardwareFault(self.error)
        return dict(self.scene)


class FakeSkill:
    """按剧本执行：每一拍调用一个函数，全部调用完就算做完。"""

    def __init__(self, *script, endless=False):
        self.script, self.endless, self.started = script, endless, []
        self.refusal = self.failure = None

    def start(self, color):
        if self.refusal:
            raise SkillRefused(self.refusal)
        self.started.append(color)
        motion = _Script(list(self.script), self.endless)
        motion.failure = self.failure
        return motion


class _Script:
    def __init__(self, script, endless):
        self.script, self.endless = script, endless

    def next(self, state):
        if self.script:
            self.script.pop(0)()
        elif not self.endless:
            return None
        return Action(state.joints, 50.0)
