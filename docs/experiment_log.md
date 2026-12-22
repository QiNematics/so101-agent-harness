# Experiment Log

This document tracks experimental configurations, observations,
results and subsequent engineering decisions.

## Experiment Index

| ID | Experiment | Status |
|----|------------|--------|
| EXP-001 | Servo configuration and calibration | Completed |
| EXP-002 | Leader-follower teleoperation | Completed |
| EXP-003 | Power supply voltage monitoring | Completed |
| EXP-004 | Relative target limit comparison | Completed |
| EXP-005 | Dual-camera integration | Planned |
| EXP-006 | Dataset recording validation | Planned |
| EXP-007 | ACT baseline training | Planned |
| EXP-008 | Real-world policy evaluation | Planned |

---

## EXP-001 — Servo Configuration and Calibration

**Objective**

Establish communication and consistent joint reference frames
for both SO-101 arms.

**Procedure**

- Configure motor IDs.
- Identify serial ports.
- Calibrate leader and follower arms.
- Verify joint position readings.

**Result**

Both robotic arms were detected and calibrated successfully.

**Status:** Completed

---

## EXP-002 — Leader-Follower Teleoperation

**Objective**

Validate real-time joint position tracking.

**Configuration**

- LeRobot 0.7.1
- Control frequency of 15 Hz
- Six motors per arm

**Result**

Teleoperation was established successfully.
Insufficient lifting performance was observed at low relative
target limits.

**Status:** Completed

---

## EXP-003 — Power Supply Voltage Monitoring

**Objective**

Investigate voltage drops during lifting attempts.

**Configuration**

- 5V 4A follower power supply
- 15 Hz sampling frequency
- 18-second recording duration

**Result**

Recorded voltage remained between 5.1 V and 5.3 V.
No sustained voltage collapse was observed.

**Data**

[Voltage telemetry](experiments/motor_limits/so101-voltage-2026-12-18.csv)

**Status:** Completed

---

## EXP-004 — Relative Target Limit Comparison

**Objective**

Evaluate the effect of relative position limits on servo
output and lifting performance.

**Results**

| Limit | Observation |
|-------|-------------|
| 3° | Insufficient lifting performance |
| 5° | Increased motor output, continued tracking limitations |
| 15° | Successful lifting during manual testing |

**Decision**

Retain 15° as the working teleoperation configuration and
conduct further validation before autonomous deployment.

**Analysis**

[Detailed troubleshooting report](troubleshooting.md)

**Status:** Completed

---

## EXP-005 — Dual-Camera Integration

**Objective**

Establish reliable visual observations for imitation learning.

**Planned Configuration**

- Fixed front-overhead RGB camera.
- Wrist-mounted RGB camera.
- Target resolution of 640 × 480.
- Target capture frequency of 30 FPS.

**Validation Criteria**

- Both cameras are detected consistently.
- Camera identities remain stable after reconnection.
- Both streams operate simultaneously.
- The gripper and manipulation workspace remain visible.
- Actual frame rates and dropped frames are measured.

**Status:** Planned