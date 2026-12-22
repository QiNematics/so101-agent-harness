# Hardware Setup

## Robot Configuration

The system consists of two SO-101 robotic arms operating
in a leader-follower configuration.

| Component | Specification |
|-----------|---------------|
| Robot Platform | SO-101 |
| Leader Arm | SO-101 Leader |
| Follower Arm | SO-101 Follower |
| Servo Model | Feetech STS3215 |
| Follower Power Supply | 5V 4A |
| Communication | USB Serial |
| Degrees of Freedom | 5 joints + 1 gripper per arm |

## Serial Port Configuration

| Device | Port | Calibration ID |
|--------|------|----------------|
| Leader | /dev/ttyACM0 | leader |
| Follower | /dev/ttyACM1 | follower |

Serial port assignments may change after reconnection.
Verify device identities before operating the robot.

## Motor Mapping

| Motor ID | Joint  |
|----------|--------|
| 1 | Shoulder Pan  |
| 2 | Shoulder Lift |
| 3 | Elbow Flex    |
| 4 | Wrist Flex    |
| 5 | Wrist Roll    |
| 6 | Gripper       |

## Teleoperation Configuration

| Parameter | Value |
|-----------|-------|
| Control Frequency | 15 Hz |
| Maximum Relative Target | 15.0 |
| Control Mode | Joint Position |

The relative target limit was selected experimentally after
investigating insufficient lifting performance at lower limits.

## Safety Precautions

- Secure both robot bases before operation.
- Verify leader and follower port assignments.
- Align both arms before starting teleoperation.
- Keep the follower workspace clear.
- Keep the external power disconnect accessible.

## Camera Configuration

Pending installation and validation.

Planned configuration:

- Fixed front-overhead RGB camera.
- Wrist-mounted RGB camera.

Initial target resolution: 640 × 480 at 30 FPS.