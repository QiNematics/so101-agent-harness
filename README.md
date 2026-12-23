# SO-101 Agent Harness

**Real-world robotic manipulation through imitation learning,
visual perception, and autonomous skill execution.**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LeRobot](https://img.shields.io/badge/LeRobot-0.7.1-yellow)
![Platform](https://img.shields.io/badge/Platform-Ubuntu_22.04-orange)
![Hardware](https://img.shields.io/badge/Hardware-SO--101-green)
![Status](https://img.shields.io/badge/Status-In_Development-blueviolet)

<p align="center">
  <a href="#assembly-photos"><img src="assets/images/hardware/so101-overview.jpg" width="720" alt="Black SO-101 leader arm with a handgrip in front of the white follower arm, both clamped to the workbench"></a>
  <br>
  <em>The black leader controls the white follower during teleoperation.</em>
</p>

## Overview

This project explores how a robotic agent can execute physical
manipulation tasks through learned motor skills, visual feedback,
and structured decision-making.

The system is built on the SO-101 robotic arm and Hugging Face
LeRobot framework.

The long-term objective is to develop a closed-loop robotic agent
capable of observing its environment, selecting appropriate skills,
verifying execution results, and recovering from failures.

## Project Objectives

- Establish reliable real-world robotic teleoperation.
- Collect synchronized visual and joint-state demonstrations.
- Train ACT policies for manipulation tasks.
- Deploy learned policies on physical hardware.
- Implement visual task completion verification.
- Develop an agent harness for multi-step execution and recovery.
- Evaluate the contribution of feedback and planning.

## Proposed System Architecture

```mermaid
flowchart TD
    A[Task Instruction] --> B[Agent Planner]
    B --> C[Skill Selection]
    C --> D[ACT Policy]
    D --> E[SO-101 Robot]
    E --> F[Physical Environment]
    F --> G[Camera Observation]
    G --> H[Visual Perception]
    H --> I[Result Verification]
    I -->|Success| J[Update Task State]
    I -->|Recoverable Failure| K[Recovery and Retry]
    I -->|Unsafe or Unknown| L[Stop and Request Assistance]
    K --> B
    J -->|Remaining Tasks| B
    J -->|All Tasks Completed| M[Task Complete]
```

The architecture above represents the planned system.
Current implementation progress is tracked below.

## Development Roadmap

### Phase 1 — Hardware and Teleoperation

- [x] Assemble SO-101 leader and follower arms
- [x] Configure servo IDs
- [x] Calibrate both robotic arms
- [x] Establish real-time teleoperation
- [x] Implement motor telemetry diagnostics
- [x] Investigate lifting performance

### Phase 2 — Perception and Data Collection

- [x] Integrate wrist and overhead RGB cameras
- [x] [Verify dual-camera recording during teleoperation](docs/experiment_log.md#exp-005--dual-camera-integration)
- [ ] Validate camera observations against joint states and actions
- [ ] Record five pilot demonstrations
- [ ] Collect the first 50 successful demonstrations
- [ ] Validate dataset quality

### Phase 3 — Imitation Learning

- [ ] Train an ACT baseline
- [ ] Deploy the policy on the physical robot
- [ ] Evaluate pick-and-place performance
- [ ] Analyze failure cases
- [ ] Train a second manipulation skill

### Phase 4 — Agent Harness

- [ ] Implement skill execution interfaces
- [ ] Implement visual result verification
- [ ] Add persistent task state
- [ ] Implement bounded retries and failure recovery
- [ ] Demonstrate multi-step manipulation

### Phase 5 — Evaluation

- [ ] Evaluate individual manipulation skills
- [ ] Compare fixed-sequence and feedback-based execution
- [ ] Evaluate LLM-based skill planning
- [ ] Measure recovery success, latency and intervention rates

## Hardware

| Component | Specification |
|-----------|---------------|
| Robot | SO-101 Leader and Follower |
| Servo Family | Feetech STS3215 |
| Follower Power Supply | 5V 4A |
| GPU | NVIDIA GeForce RTX 4080 |
| GPU Memory | 16 GB |
| Camera System | [Wrist and overhead RGB cameras](docs/hardware_setup.md#camera-configuration), 640 × 480 MJPG input |

### Assembly photos

The two arms each use six servos. The labels keep the leader and follower sets separate while assigning the same joint IDs on both arms.

| 1. Servo layout | 2. Controller boards |
| :--- | :--- |
| [![Twelve servos arranged in two numbered rows](assets/images/hardware/servo-layout.jpg)](assets/images/hardware/servo-layout.jpg) | [![Two USB controller boards beside the labeled servos](assets/images/hardware/controller-boards.jpg)](assets/images/hardware/controller-boards.jpg) |
| **3. Arm assembly** | **4. Cable routing** |
| [![Partially assembled black arm with the servo horn exposed](assets/images/hardware/arm-assembly.jpg)](assets/images/hardware/arm-assembly.jpg) | [![Servo leads routed along the leader arm from the base to the handle](assets/images/hardware/cable-routing.jpg)](assets/images/hardware/cable-routing.jpg) |

[Joint IDs and hardware configuration](docs/hardware_setup.md#motor-mapping)

## Software Environment

| Component | Version |
|-----------|---------|
| Ubuntu | 22.04 LTS |
| Python | 3.12 |
| LeRobot | 0.7.1 |
| PyTorch | 2.15.0+cu132 |

See the [environment setup](docs/environment_setup.md)
for additional details.

## Engineering Highlight

### Investigating Insufficient Servo Lifting Performance

During hardware commissioning, the shoulder and elbow joints
experienced difficulty lifting against gravity.

Custom telemetry scripts were developed to investigate voltage,
current feedback, motor drive duty cycle, and position tracking.

![Motor telemetry comparison](assets/diagrams/so101-3-vs-5.svg)

| Metric | 3° Limit | 5° Limit |
|--------|---------:|---------:|
| Shoulder current | 58.5 mA | 149.5 mA |
| Elbow current | 65.0 mA | 169.0 mA |
| Drive duty cycle | 15.2% | 24.0% |

Measurements represent selected stationary tracking-error intervals.
The physical configurations differed between runs.

Increasing the relative target limit improved motor output.
A subsequent manual test at 15° restored lifting performance
under the tested conditions.

[Read the complete engineering analysis](docs/troubleshooting.md)

## Repository Structure

```text
so101-agent-harness/
├── assets/           # Experimental charts and visual assets
├── configs/          # Configuration templates
├── docs/             # Documentation and experiment records
├── scripts/
│   ├── diagnostics/  # Hardware telemetry and diagnostics
│   ├── collect_data/ # Demonstration collection
│   ├── training/     # Policy training
│   └── evaluation/   # Policy evaluation
├── src/
│   ├── perception/   # Visual perception
│   ├── skills/       # Manipulation skill interfaces
│   └── agent/        # Planning and recovery
├── tests/            # Automated tests
└── requirements.txt
```

Some directories are placeholders for planned development.

## Getting Started

### Environment

The current development environment uses Conda.

```bash
conda activate lerobot
```

A dependency snapshot is provided in `requirements.txt`.
Clean installation remains to be verified.

### Hardware Configuration

Create a local configuration from the provided template
when setting up a new machine.

```bash
mkdir -p configs/local
cp -n configs/robot.env.example configs/local/robot.env
```

Identify the serial devices.

```bash
ls -l /dev/serial/by-id/
```

Edit `configs/local/robot.env` with the correct device identifiers
and load the configuration.

```bash
source configs/local/robot.env
```

### Safety

The motor diagnostics initiate physical robot teleoperation.
The wrist and dual-camera recorders operate independently of the arms.

Before operating the robot:

- Verify device assignments and calibration.
- Align the leader and follower arms.
- Clear the robot workspace.
- Keep the power disconnect accessible.
- Stop execution if unexpected motion occurs.

## Documentation

| Document | Description |
|----------|-------------|
| [Hardware Setup](docs/hardware_setup.md) | Robot configuration and calibration |
| [Environment Setup](docs/environment_setup.md) | Software and GPU configuration |
| [Troubleshooting](docs/troubleshooting.md) | Engineering investigations |
| [Three-Ball Imitation](docs/three_ball_imitation.md) ([中文](docs/three_ball_imitation.zh-CN.md)) | Recording, ACT and SmolVLA training, results and limits |
| [Experiment Log](docs/experiment_log.md) | Experimental history and planned evaluations |

## Current Milestone

**v0.1.0 — Hardware Bring-up and Teleoperation**

Both cameras captured a successful green-ball pick-and-place during
teleoperation at about 29.5 FPS per view. The next step is to record
five pilot demonstrations with camera images, joint states and actions.

## Acknowledgements

This project builds on the following open-source resources:

- [Hugging Face LeRobot](https://github.com/huggingface/lerobot)
- [TheRobotStudio SO-ARM100 and SO-101](https://github.com/TheRobotStudio/SO-ARM100)
- [Action Chunking with Transformers](https://github.com/tonyzhaozh/act)
