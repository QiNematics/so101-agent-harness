# Troubleshooting and Engineering Analysis

This document records hardware and software issues encountered
during the commissioning of the SO-101 robotic system.

## 1. Insufficient Lifting Performance

### 1.1 Problem Description

During leader-follower teleoperation, the follower arm exhibited
asymmetric movement performance.

- Joint 2 (shoulder lift) could lower the arm but struggled to lift it.
- Joint 3 (elbow flex) showed similar behavior.
- Both joints remained responsive to communication.
- The problem varied with the physical configuration of the arm.

### 1.2 Initial Hypotheses

The following potential causes were investigated:

1. Insufficient power supply capacity.
2. Incorrect joint calibration.
3. Mechanical resistance or excessive gravitational load.
4. Servo protection mechanisms.
5. Restrictive software position limits.

### 1.3 Experimental Setup

| Parameter | Value |
|-----------|-------|
| Robot | SO-101 Follower |
| Servo | Feetech STS3215 |
| Power Supply | 5V 4A |
| Control Frequency | 15 Hz |
| Sampling Duration | 18 seconds per diagnostic run |
| Monitored Joints | Shoulder Lift and Elbow Flex |

Custom diagnostic scripts were used to collect telemetry during
teleoperation through the existing motor bus connection.

Recorded variables included:

- Requested joint position
- Measured joint position
- Commanded joint position
- Servo voltage
- Current feedback
- Motor drive duty cycle
- Torque enable status
- Temperature
- Servo error status

### 1.4 Understanding the Position Limit

LeRobot provides a safety parameter called `max_relative_target`.

The commanded position is calculated as:

```python
error = requested_position - current_position

safe_error = max(-limit, min(error, limit))

commanded_position = current_position + safe_error
```

When a joint cannot overcome gravity, its measured position
may remain nearly constant. A small relative target limit
restricts the position error available to the servo controller.

This may prevent the controller from generating sufficient
output to initiate movement.

### 1.5 Experimental Results

The following measurements are medians from selected intervals
where both joints reached their relative target limits and
their encoder positions remained unchanged.

| Metric | 3° Limit | 5° Limit |
|--------|---------:|---------:|
| Shoulder current | 58.5 mA | 149.5 mA |
| Elbow current | 65.0 mA | 169.0 mA |
| Shoulder drive duty cycle | 15.2% | 24.0% |
| Elbow drive duty cycle | 15.2% | 24.0% |
| Shoulder voltage | 5.2 V | 5.2 V |
| Elbow voltage | 5.2 V | 5.1 V |
| Servo fault detected | No | No |

### 1.6 Experimental Visualization

![Motor telemetry comparison](../assets/diagrams/so101-3-vs-5.svg)

### 1.7 Findings

Increasing the relative target limit from 3° to 5° produced:

- Approximately 156% higher shoulder current feedback.
- Approximately 160% higher elbow current feedback.
- Approximately 58% higher motor drive duty cycle.

No significant sustained voltage collapse was observed during
the recorded intervals.

A subsequent teleoperation test using a relative target limit
of 15° successfully restored lifting performance under the
tested conditions.

### 1.8 Limitations

- The arm configurations differed between experimental runs.
- Telemetry was sampled at 15 Hz, which may miss short transients.
- Drive duty cycle does not directly measure mechanical torque.
- The 15° configuration was validated through physical observation
  without an equivalent telemetry recording.
- Maximum payload and long-term thermal stability remain untested.

### 1.9 Conclusion

The results support the hypothesis that restrictive position
limits contributed to insufficient lifting performance.

The 15° configuration was retained as the working configuration
for subsequent manual teleoperation tests.

Further evaluation should use matched initial poses, repeated
trials and synchronized telemetry.

### 1.10 Supporting Data

- [3° telemetry](experiments/motor_limits/so101-effort-195600.csv)
- [5° telemetry](experiments/motor_limits/so101-effort-5deg-200206.csv)
- [Voltage measurements](experiments/motor_limits/so101-voltage-2026-12-18.csv)
- [Diagnostic scripts](../scripts/diagnostics/)

---

## 2. Unexpected Wrist Rotation During Startup

### Problem

The follower wrist rotated approximately 180° when
teleoperation started.

### Investigation

The leader and follower wrist orientations were physically
aligned and their encoder readings were compared.

A significant angular mismatch was identified.

### Resolution

Both wrist orientations were realigned and calibration
was repeated.

Subsequent teleoperation tests showed improved alignment.

### Engineering Lesson

Physical alignment and consistent joint reference frames
are essential for reliable leader-follower teleoperation.

---

## 3. Abnormal Joint Movement After Calibration

### Problem

The follower elbow occasionally moved toward its maximum
joint position despite a different leader command.

### Investigation

Joint calibration ranges, encoder readings and commanded
positions were inspected.

A possible internal servo state issue was considered.

### Resolution

The follower servo power supply was disconnected and restored
after repositioning the arm. Calibration was subsequently
verified and repeated where necessary.

Normal following behavior was restored.

### Engineering Lesson

Servo state, calibration data and physical joint configuration
should all be checked when investigating unexpected movement.

The precise root cause was not conclusively established.