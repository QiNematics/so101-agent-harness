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
| EXP-005 | Dual-camera integration | Completed |
| EXP-006 | Dataset recording validation | Planned |
| EXP-007 | ACT baseline training | Planned |
| EXP-008 | Real-world policy evaluation | Planned |
| EXP-009 | House drawing with the follower arm | Completed |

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

**2026-12-22 · Completed**

The wrist and overhead cameras both sustained about 29.5 FPS during
teleoperation. We kept MJPG input and the two direct USB connections.
The two-port hub also worked well with MJPG.

### Capture format

We first checked the wrist view with the [wrist recorder](../scripts/diagnostics/wrist_camera_test.py).
Both 30-second trials captured 886 frames at 29.51 FPS. We then ran
both cameras together with the arm stationary, requesting 640 × 480
at 30 FPS per camera for 30 seconds.

| USB input | Wrist FPS | Overhead FPS | Longest overhead interval | Overhead gaps > 66.7 ms |
|---|---:|---:|---:|---:|
| YUYV | 29.50 | 18.05 | 241.6 ms | 209 |
| MJPG | 29.50 | 29.50 | 40.3 ms | 0 |

The overhead stream recovered when we switched to MJPG. The
[dual-camera recorder](../scripts/diagnostics/dual_camera_test.py) now
checks the input format before recording H.264 video and CSV timestamps.

### USB comparison during teleoperation

We recorded three 30-second trials with MJPG. LeRobot ran separately
at a requested 15 Hz with `max_relative_target=15.0`.
Paired counts and rates list the wrist view first.

| Start time | Connection | Frames | FPS | Longest gap across both views | Median offset | 95th percentile offset |
|---|---|---:|---:|---:|---:|---:|
| 19:26:07 | Two-port hub | 885 / 885 | 29.50 / 29.50 | 38.8 ms | 11.63 ms | 11.77 ms |
| 19:27:48 | Two-port hub | 886 / 885 | 29.50 / 29.50 | 39.6 ms | 5.42 ms | 6.18 ms |
| 19:31:42 | Direct USB | 885 / 885 | 29.51 / 29.51 | 38.6 ms | 10.47 ms | 14.43 ms |

All six videos decoded with frame counts matching their CSV logs.
No interval exceeded 66.7 ms, twice the requested frame period.
For each wrist frame, we measured the absolute time difference to the
nearest overhead frame on the same host clock. These offsets describe
frame arrival after image conversion. Sensor exposure timing and
alignment with robot actions remain unverified.

The direct connection showed no clear advantage in these three trials.
We kept the current ports to preserve the [camera mapping](hardware_setup.md#camera-configuration).
Raw recordings and timing logs stay local under `outputs/camera_test/`.

### Green-ball pick-and-place

In the direct USB trial, the gripper held the green ball by 9 s,
carried it over the container by 17.5 s and released it around 21 s.
The overhead view showed the approach and transfer. The near rim partly
hid the ball after release, and the wrist view confirmed it stayed inside.
We kept both camera angles.

### Startup issue

One teleoperation start failed with a checksum error while enabling
torque on follower motor 3 (`elbow_flex`). All 60 subsequent group reads
and 50 individual elbow reads succeeded at idle. Later teleoperation
worked. The cause remains open.

---

## EXP-006 — Dataset Recording Validation

**Status** Planned

Record five pilot episodes of the green-ball task with `lerobot-record`.
Check both camera views, joint observations, actions and timestamps
together before collecting 50 successful demonstrations. EXP-005
captured video and frame timing only.

---

## EXP-009 — House Drawing with the Follower Arm

**2026-12-23 · Completed**

The follower traced a 60 mm house in the air with an empty gripper. All
errors are computed from the encoders and do not include calibration
error or gear backlash.

| Run | Setting | RMS error | Maximum error |
|---|---|---:|---:|
| 1 | P=16, old calibration | 2.22 mm | 9.07 mm |
| 2 | P=32, old calibration | 1.22 mm | 4.75 mm |
| 3 | P=32, new calibration with zero correction | 1.48 mm | 6.63 mm |
| 4 | As run 3, nearer the base | 1.06 mm | 3.39 mm |
| 5 | As run 4, with proportional correction 0.75 | 0.82 mm | 3.19 mm |

Each setting ran once, so the table alone does not prove what caused a
difference. We therefore repeated the comparison of runs 4 and 5 in
pairs. In 3 complete pairs the contour RMS fell from 0.99 to 0.72 mm
(95% interval of the difference: 0.13 to 0.41 mm). The series stopped
after 7 of 10 passes because the arm was touched from outside.

The follower was recalibrated during this work. The servos hold the new
calibration, and LeRobot needs the matching file. Joint zeros moved by
up to 5.5°, so earlier recordings are slightly off under the new one.

The servo delay is about 9 ms. Static friction is the main cause of the
jagged lines. The supply of motor 6 is basically normal, and its rare low
voltage readings are almost certainly single misreadings.

[Full record, safety rules and commands](house_drawing.md) ·
[Data](experiments/house_drawing/)
