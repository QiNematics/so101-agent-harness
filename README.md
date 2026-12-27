# SO-101 Agent Harness

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LeRobot](https://img.shields.io/badge/LeRobot-0.7.1-yellow)
![Platform](https://img.shields.io/badge/Platform-Ubuntu_22.04-orange)
![Hardware](https://img.shields.io/badge/Hardware-SO--101-green)

English | [中文](README.zh-CN.md)

<!-- QI: write 3 to 5 sentences here, in your own words. Hints:
     1. What does the arm do, in one sentence that a stranger understands?
     2. Why did you build it? What did you want to find out?
     3. Which part did you decide or write yourself, and what did you use AI assistance for?
     4. What surprised you most?
     Then delete this comment and the line below. -->
_(Introduction: to be written by Qi.)_

![The arm puts the green ball and then the blue ball into the box and leaves the pink one](assets/demo/order_green_blue.gif)

*One run from the instruction test, 6x speed. The pauses while the language model thinks are included. [Video at 2x](assets/demo/order_green_blue.mp4)*

## What it does

A person types a sentence such as "Green ball first, then the blue one. Don't touch the pink one." A language model turns it into a goal, a person confirms the goal, and the arm carries it out: pick a ball, look at the result, retry or ask for help.

The learned grasp policy moves the arm. The language model never does. Everything between the two is ordinary code that checks, limits and records.

## Structure

```mermaid
flowchart TD
    P["Person"] -->|"sentence"| L["Planner<br/>language model or fixed rules"]
    L -->|"goal"| C{"Person confirms"}
    C --> R["Rules in code<br/>only balls in the goal, retry limit,<br/>when to call a person"]
    L -->|"observe, pick_and_place,<br/>go_home, stop"| R
    R --> T["Tools<br/>time limits, stop, result check"]
    T --> V["Front camera<br/>where is each ball?"]
    T --> A["ACT policy<br/>proposes the next arm target"]
    A --> W["Check before closing<br/>wrist camera, small corrections"]
    W --> S["SO-101 arm"]
    S --> V
    V -->|"in the box, on the mat, unclear"| T
    T -->|"status and reason"| L
    R -->|"not safe or not clear"| H["Stop and ask a person"]
```

| Layer | Decides | Code |
| --- | --- | --- |
| Planner | which balls, in what order, what to try next | [llm_planner.py](src/agent/llm_planner.py), [planner.py](src/agent/planner.py) |
| Rules | which calls are allowed, how often to retry, when to ask a person | [retry.py](src/agent/retry.py) |
| Tools | time limits, stopping, whether it really worked | [tools.py](src/agent/tools.py) |
| Perception | where each ball is, from the front camera | [balls.py](src/perception/balls.py) |
| Policy | the next arm target, 30 times a second | [marked_act.py](src/robot/marked_act.py) |
| Check before closing | whether the ball is between the fingers, small corrections | [grasp_check](src/robot/grasp_check) |

Four design decisions:

- **"The policy finished" is not success.** The tool looks at the picture again and checks the gripper. It may also answer `uncertain`.
- **The camera is the state.** There is no state file, so a restart does not pick a ball that is already in the box.
- **The language model cannot loosen a limit.** Allowed balls, the number of tries, stopping and unlocking are enforced in code. It sees text only, no pictures.
- **Only a person can unlock** the arm after a stop or a hardware fault.

The full reasons are in the [design summary](docs/ball_tools.md) ([longer version in Chinese](docs/ball_tools.zh-CN.md)).

## Results on the real arm

All tests were run on one table, with one box and pink, blue and green balls. Rules, layouts and code version were fixed before each test. Intervals are 95% Wilson intervals.

| Test | Planner | Result | Interval | Data |
| --- | --- | --- | --- | --- |
| Ten new instructions | language model | 10 of 10 | 72% to 100% | [rows](scripts/evaluation/order_test/results_1.csv) |
| Three balls, first test | fixed rules | 9 of 10 rounds, 29 of 30 balls | rounds 60% to 98% | [rows](docs/experiments/round_test/2026-12-26.csv) |
| Three balls, second test | fixed rules | stopped after 7 rounds, 4 good, **no rate** | | [rows](docs/experiments/round_test/2026-12-26_test2_stopped.csv) |
| Three balls, third test | fixed rules | 8 of 10 rounds, 28 of 30 balls | rounds 49% to 94% | [rows](docs/experiments/round_test/2026-12-26_test3.csv) |

The program changed between the tests, so they must not be added up.

**Ten instructions.** Eight asked for something the arm can do, for example "put away the ball that has the colour of grass" (in Chinese). Two should not be carried out: one was unclear, one was impossible. The planner asked back once and refused once, and the arm did not move. All 16 balls were held at the first try. Of the balls that had to stay, 7 could be measured, and none moved more than 0.04 cm. The model took 2.5 s per reply (median). A person confirmed every goal before the arm moved, so this is not a test without supervision.

**In simulation,** with the real language model and a simulated table, the planner solved 11 of 11 cases once each. The fixed rules solved 2 of 11, because they cannot read instructions.

## What did not work

- **The second ball always failed at first.** The recordings that were checked all started with an empty box. The policy apparently took "ball in the box" for "done". Painting the balls already in the box out of the policy's picture fixed it. [Details](docs/ball_tools.md#why-the-second-ball-failed)
- **The check before closing is not proven.** With it 34 of 36 grasps held, without it 28 of 36 (exact p = 0.109). It stays on because it also recognises a missed grasp.
- **More recordings near the base showed no clear gain.** In a small comparison with the same three layouts, the new policy held 9 of 9 balls. The old one held 9 of 10, with one ball pushed away. That is too few to tell them apart.
- **SmolVLA ignored the text.** After fine-tuning, with new layouts it moved towards the named ball in 49% of the offline test cases, which is chance. It had memorised the recordings. A second recipe is prepared.

## Limits

- One table, one box, three colours, and only places inside the recorded area.
- Balls that touch each other are not picked. The program stops and asks.
- The planner is a cloud model, so it needs a network connection.
- Changing the instruction while the arm moves works in simulation only and is on a separate branch.

## Repository

```text
src/agent/        planners, rules, tools
src/perception/   finding the balls in the front picture
src/robot/        arm, policy, check before closing
scripts/          programs to run the arm, tests, recording, training
tests/            unit tests and simulated runs
docs/             design notes, experiments, hardware
```

The recordings and the trained weights are **not** in the repository, so the arm programs do not run from a fresh clone. The tests use a simulated arm and no hardware. They need Linux, `bwrap` and an environment with LeRobot (set `PYTHON` to its interpreter). Tests that need the private recordings are skipped:

```bash
bash scripts/test_without_hardware.sh
```

With the arm, the weights and the cameras in place:

```bash
bash scripts/run_agent.sh --order "Green ball first, then the blue one."
```

The arm moves after the goal is confirmed. Clear the table and keep the power switch within reach.

## Hardware

| Part | |
| --- | --- |
| Arms | SO-101 leader and follower, Feetech STS3215 servos |
| Cameras | one fixed in front, one on the wrist, 640 × 480 |
| Computer | Ubuntu 22.04, NVIDIA RTX 4080 (16 GB) |
| Software | Python 3.12, LeRobot 0.7.1 |
| Demonstrations | 185 teleoperated recordings for the policy used in the tests, some of them held out |

<details>
<summary>Assembly photos</summary>

The two arms each use six servos. The labels keep the leader and follower sets separate while assigning the same joint IDs on both arms.

| 1. Servo layout | 2. Controller boards |
| :--- | :--- |
| [![Twelve servos arranged in two numbered rows](assets/images/hardware/servo-layout.jpg)](assets/images/hardware/servo-layout.jpg) | [![Two USB controller boards beside the labeled servos](assets/images/hardware/controller-boards.jpg)](assets/images/hardware/controller-boards.jpg) |
| **3. Arm assembly** | **4. Cable routing** |
| [![Partially assembled black arm with the servo horn exposed](assets/images/hardware/arm-assembly.jpg)](assets/images/hardware/arm-assembly.jpg) | [![Servo leads routed along the leader arm from the base to the handle](assets/images/hardware/cable-routing.jpg)](assets/images/hardware/cable-routing.jpg) |

</details>

At the beginning the shoulder and elbow could hardly lift the arm. Measuring voltage, current and drive showed that a software limit on each step was a main reason. With a larger limit the arm lifted normally: [the investigation](docs/troubleshooting.md).

## More documents

[Hardware setup](docs/hardware_setup.md) · [Environment](docs/environment_setup.md) · [Troubleshooting](docs/troubleshooting.md) · [Experiment log](docs/experiment_log.md)

## Built on

[Hugging Face LeRobot](https://github.com/huggingface/lerobot) · [SO-ARM100 and SO-101](https://github.com/TheRobotStudio/SO-ARM100) · [Action Chunking with Transformers](https://github.com/tonyzhaozh/act)
