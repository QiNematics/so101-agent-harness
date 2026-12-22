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

Two RGB cameras capture the follower gripper and workspace. Both report
the same serial number. Use the physical USB paths under `/dev/v4l/by-path/`
and verify the views again after moving either cable.

| View | Device during the direct USB test | USB path relative to `/dev/v4l/by-path/` |
|---|---|---|
| Wrist | `/dev/video2` | `pci-0000:00:14.0-usb-0:9:1.0-video-index0` |
| Overhead | `/dev/video4` | `pci-0000:00:14.0-usb-0:7:1.0-video-index0` |

To repeat the camera test on this workstation, close any previews and
run the following from the project root in the `lerobot` environment.

```bash
ls -l /dev/v4l/by-path/
python scripts/diagnostics/dual_camera_test.py \
  --wrist /dev/v4l/by-path/pci-0000:00:14.0-usb-0:9:1.0-video-index0 \
  --overhead /dev/v4l/by-path/pci-0000:00:14.0-usb-0:7:1.0-video-index0 \
  --seconds 30
```

Press Enter when both cameras are ready. The recorder requests
640 × 480 MJPG at 30 FPS per view and saves two MP4s, two timing
CSVs and a summary under `outputs/camera_test/`. Teleoperation runs
independently. Stopping the recorder leaves teleoperation running.

[Camera format and USB comparison](experiment_log.md#exp-005--dual-camera-integration)
