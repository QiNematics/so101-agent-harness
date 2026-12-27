# SO-101 Agent Harness

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LeRobot](https://img.shields.io/badge/LeRobot-0.7.1-yellow)
![Platform](https://img.shields.io/badge/Platform-Ubuntu_22.04-orange)
![Hardware](https://img.shields.io/badge/Hardware-SO--101-green)

[English](README.md) | 中文

我用一只开源机械臂 SO-101 做了一个能看懂一句话指令的收球系统。比如我打一句“先收绿球，再收蓝球，粉球别动”，它会照着顺序把球放进盒子，不碰粉球。

系统分成三部分：大模型只决定收哪个球、按什么顺序；用模仿学习训练的 ACT 模型负责抓；检查程序在合拢前看手有没有对准，放完后再确认球真的进了盒子，没夹住就重试，处理不了就叫人。大模型不直接控制关节：它最多选错球，手臂怎么动不由它决定，动手前也由我确认目标。

在真机上，我用事先定好的 10 条新指令做了测试，10 条全部成功，每次动手前由我确认目标。样本不多，失败的测试和没做成的部分也写在下面。

训练数据由我自己录制，重试和叫人的规则由我制定。其余代码大多是和 Claude Code 一起完成的。

我做这个项目，是想弄懂从传统控制、模仿学习到大模型规划，一套机器人系统怎样连起来。最让我意外的是，简单的 ACT 模型也有一定的泛化能力：在录制过的范围里，球放在没录过的位置，它多数时候也能夹住。

![手臂先把绿球、再把蓝球放进盒子，粉球留在原处](assets/demo/order_green_blue.gif)

*指令测试里的一次运行，6 倍速。大模型思考时的停顿没有剪掉。[2 倍速视频](assets/demo/order_green_blue.mp4)*

## 它能做什么

人打一句话，比如“先收绿球，再收蓝球，别碰粉球”。大模型把这句话变成目标，人确认以后，手臂去做：抓一个球，看结果，再决定重试还是叫人。

让手臂动的是学出来的抓取模型，大模型从不直接控制手臂。两者之间是普通的程序，负责检查、限制和记录。

## 结构

```mermaid
flowchart TD
    P["人"] -->|"一句话"| L["规划器<br/>大模型或者固定规则"]
    L -->|"目标"| C{"人确认"}
    C --> R["程序里的规则<br/>只收目标里的球、重试上限、<br/>什么时候叫人"]
    L -->|"observe、pick_and_place、<br/>go_home、stop"| R
    R --> T["工具<br/>超时、停止、检查结果"]
    T --> V["固定相机<br/>每个球在哪里"]
    T --> A["ACT 模型<br/>给出手臂的下一个目标"]
    A --> W["合拢前检查<br/>腕部相机，小步修正"]
    W --> S["SO-101 手臂"]
    S --> V
    V -->|"在盒子里、在垫子上、看不清"| T
    T -->|"状态和原因"| L
    R -->|"不安全或者不清楚"| H["停下叫人"]
```

| 层 | 决定什么 | 代码 |
| --- | --- | --- |
| 规划器 | 收哪些球、什么顺序、下一步试什么 | [llm_planner.py](src/agent/llm_planner.py)、[planner.py](src/agent/planner.py) |
| 规则 | 哪些调用允许、最多重试几次、什么时候叫人 | [retry.py](src/agent/retry.py) |
| 工具 | 超时、停止、到底有没有做成 | [tools.py](src/agent/tools.py) |
| 感知 | 从固定相机的画面看每个球在哪里 | [balls.py](src/perception/balls.py) |
| 抓取模型 | 手臂的下一个目标，每秒 30 次 | [marked_act.py](src/robot/marked_act.py) |
| 合拢前检查 | 球在不在手指之间，要不要小步修正 | [grasp_check](src/robot/grasp_check) |

四个设计决定：

- **“模型做完了”不算成功。** 工具会再看一次画面，再检查夹爪。看不清时可以回答 `uncertain`。
- **状态以相机为准。** 没有状态文件，所以重启以后不会再去抓已经在盒子里的球。
- **大模型不能放宽限制。** 能抓哪些球、最多试几次、停止和解锁都由程序强制。它只收到文字，看不到画面。
- **只有人能解锁。** 停止或者硬件出错以后都是这样。

完整的理由见[设计说明](docs/ball_tools.zh-CN.md)。

## 真机成绩

所有测试都在同一张桌子上，用同一个盒子和粉、蓝、绿三种球。每次测试之前先定好规则、摆法和代码版本。区间是 95% 的 Wilson 区间。

| 测试 | 规划器 | 结果 | 区间 | 数据 |
| --- | --- | --- | --- | --- |
| 10 条新指令 | 大模型 | 10 条全部成功 | 72% 到 100% | [逐条记录](scripts/evaluation/order_test/results_1.csv) |
| 收三个球，第 1 次 | 固定规则 | 10 轮成功 9 轮，30 个球收好 29 个 | 按轮 60% 到 98% | [逐轮记录](docs/experiments/round_test/2026-12-26.csv) |
| 收三个球，第 2 次 | 固定规则 | 做了 7 轮就停，成功 4 轮，**不算成功率** | | [逐轮记录](docs/experiments/round_test/2026-12-26_test2_stopped.csv) |
| 收三个球，第 3 次 | 固定规则 | 10 轮成功 8 轮，30 个球收好 28 个 | 按轮 49% 到 94% | [逐轮记录](docs/experiments/round_test/2026-12-26_test3.csv) |

几次测试之间程序改过，所以不能加在一起算。

**10 条指令。** 8 条是手臂能做的，比如“把和草地一个颜色的球收起来”。另外 2 条不该直接做：一条说得不清楚，一条做不到。大模型一次反问、一次说明做不到，手臂都没有动。16 个球都是第一次就夹住。要留下的球里量到 7 个，移动都不超过 0.04 cm。大模型每次回答的中位数是 2.5 秒。每个目标都由人确认过手臂才动，所以这不是没有人看着的成绩。

**模拟桌面**上用真的大模型试了 11 种情况，每种一次，全部做对。固定规则只做对 2 种，因为它听不懂指令。

## 没有成功的地方

- **一开始第二个球总是失败。** 查过的录制里，开始时盒子都是空的，模型很可能把“盒子里有球”当成了“做完了”。把盒子里已有的球从模型看到的画面里抹掉以后，就好了。[详细说明](docs/ball_tools.zh-CN.md#第二个球为什么失败)
- **合拢前检查的作用还没有证明。** 用它时 36 次夹住 34 次，不用时夹住 28 次（精确检验 p = 0.109）。它一直开着，因为它还能认出夹空了。
- **在底座附近补录，看不出明显的好处。** 用同样的三种摆法小范围比较，新模型 9 次夹住 9 次。旧模型 10 次夹住 9 次，有一次把球推走了。次数太少，分不出好坏。
- **SmolVLA 不听文字。** 微调以后，在没见过的摆法上，离线测试里它朝正确的球动的比例是 49%，和乱猜一样。它记住了录制的动作。第二种训练方法让它只看画面猜不出答案，但也没有成功：没见过的摆法 49%，训练过的摆法 47%，而训练前定好的标准是 85%。没有发现程序错误。原因可能是模型小、数据少，但还没有证明，所以先停在这里。

## 已知的限制

- 只有一张桌子、一个盒子、三种颜色，球要放在录制过的范围里。第 1 次和第 3 次三球测试里，球离最近的录制抓取位置中位数约 0.6 cm，最远 1.4 cm，所以更远的地方行不行还不知道。
- 贴在一起的球不抓，程序会停下叫人。
- 大模型在云端，所以要联网。
- 手臂动的时候改主意，只在模拟里验证过，放在单独的分支。

## 仓库

```text
src/agent/        规划器、规则、工具
src/perception/   在固定相机的画面里找球
src/robot/        手臂、抓取模型、合拢前检查
scripts/          真机程序、测试、录制、训练
tests/            单元测试和模拟运行
docs/             设计说明、实验、硬件
```

录制的数据和训练好的模型**不在**仓库里，所以只克隆仓库不能运行真机程序。测试用模拟手臂，不碰硬件。需要 Linux、`bwrap` 和装好 LeRobot 的环境（用 `PYTHON` 指定它的解释器）。要用到私有录制的测试会自动跳过：

```bash
bash scripts/test_without_hardware.sh
```

手臂、模型和相机都准备好以后：

```bash
bash scripts/run_agent.sh --order "先收绿球，再收蓝球"
```

确认目标以后手臂就会动。先清空桌面，手要够得到电源开关。

## 硬件

| 部分 | |
| --- | --- |
| 手臂 | SO-101 主臂和从臂，Feetech STS3215 舵机 |
| 相机 | 一个固定在前方，一个在腕部，640 × 480 |
| 电脑 | Ubuntu 22.04，NVIDIA RTX 4080（16 GB） |
| 软件 | Python 3.12，LeRobot 0.7.1 |
| 示范 | 测试用的模型有 185 段遥操作录制，其中一部分留出不训练 |

<details>
<summary>组装照片</summary>

两只手臂各有六个舵机。标签把主臂和从臂的舵机分开，两边的关节编号相同。

| 1. 舵机 | 2. 控制板 |
| :--- | :--- |
| [![Twelve servos arranged in two numbered rows](assets/images/hardware/servo-layout.jpg)](assets/images/hardware/servo-layout.jpg) | [![Two USB controller boards beside the labeled servos](assets/images/hardware/controller-boards.jpg)](assets/images/hardware/controller-boards.jpg) |
| **3. 组装手臂** | **4. 走线** |
| [![Partially assembled black arm with the servo horn exposed](assets/images/hardware/arm-assembly.jpg)](assets/images/hardware/arm-assembly.jpg) | [![Servo leads routed along the leader arm from the base to the handle](assets/images/hardware/cable-routing.jpg)](assets/images/hardware/cable-routing.jpg) |

</details>

刚开始时，肩和肘几乎抬不起手臂。量了电压、电流和驱动以后，发现一个主要原因是软件里每一步的限制。放宽以后，手臂就能正常抬起：[排查过程](docs/troubleshooting.md)（英文）。

## 其他文档

[硬件设置](docs/hardware_setup.md) · [软件环境](docs/environment_setup.md) · [故障排查](docs/troubleshooting.md) · [实验记录](docs/experiment_log.md)（都是英文）

## 用到的开源项目

[Hugging Face LeRobot](https://github.com/huggingface/lerobot) · [SO-ARM100 和 SO-101](https://github.com/TheRobotStudio/SO-ARM100) · [Action Chunking with Transformers](https://github.com/tonyzhaozh/act)

## 许可证

[MIT](LICENSE)
