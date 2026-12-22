# Development Environment

## Overview

This project uses LeRobot for real-world robotic manipulation,
imitation learning, and autonomous skill execution with the SO-101.

## System Configuration

| Component | Version |
|-----------|---------|
| Operating System | Ubuntu 22.04.5 LTS |
| Python | 3.12.16 |
| LeRobot | 0.7.1 |
| PyTorch | 2.15.0+cu132 |
| CUDA Runtime | 13.2 |
| GPU | NVIDIA GeForce RTX 4080 |
| NVIDIA Driver | 580.196.07 |
| Driver-reported CUDA Version | 13.0 |
| GPU Memory | 16 GB |
| Environment Manager | Miniforge / Conda |

## Environment Activation

Activate the existing development environment.

    conda activate lerobot

## Dependency Snapshot

The current Python package versions are recorded in
requirements.txt using pip freeze.

Reproduction in a clean environment remains to be verified.

## GPU Verification

    python -c "import torch; print(torch.cuda.is_available())"

Expected output:

    True

## Validation Status

- [x] LeRobot installation
- [x] CUDA availability
- [x] Serial communication
- [x] Servo calibration
- [x] Real-world teleoperation
- [ ] Camera integration
- [ ] Dataset recording
- [ ] ACT training
- [ ] Policy deployment