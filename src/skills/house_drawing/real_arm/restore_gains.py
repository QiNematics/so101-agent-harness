"""脚本被强行中断时用：按备份把 P 改回去并读回。不改扭矩状态。"""

import json
from paths import LOGS
from arm import RealArm

g = json.loads((LOGS / "gains_backup.json").read_text(encoding="utf-8"))
a = RealArm()
a.set_p({int(i): v[0] for i, v in g.items()})
print("增益：", a.gains(), "扭矩：", a.torque_flags())
a.close()
