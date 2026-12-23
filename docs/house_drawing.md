# House Drawing with the Follower Arm

[中文版](house_drawing.zh-CN.md)

An SO-101 follower arm (six Feetech STS3215 servos) traces a house in the air in one stroke, with an empty gripper. The code is in [`src/skills/house_drawing/`](../src/skills/house_drawing/), the calibration and the logs of the real runs are in [`docs/experiments/house_drawing/`](experiments/house_drawing/). This page records the results and the conclusions, including those that turned out to be wrong. No pen was mounted and nothing was drawn on paper.

![The five real traces](../assets/images/house_drawing/compare_runs.png)

Grey is the target, red is the gripper tip position computed from the encoders (top view).

## Where this comes from

The work was done in the night of 22 to 23 December 2026 on the Windows side of the workstation, outside this repository, and added here on 23 December. The commits rebuild its steps from the final code and from dated copies that start at 01:47. Everything earlier is the 01:47 code split by topic. Paths, formatting and serial port handling were adapted, so **no commit is the exact code that ran that night**.

| Time on 23 December | Step |
|---|---|
| 00:43 | Backup of the old calibration |
| before 01:00 | Runs 1 (P=16) and 2 (P=32) with the old calibration |
| 01:00–01:09 | New calibration and table touch check |
| before 01:46 | Run 3 with the new calibration |
| before 01:56 | Run 4 at the `near` place |
| before 02:31 | Delay measurement |
| before 02:38 | Run 5 with correction 0.75 |
| 02:47–03:00 | Repeated test, 7 passes |

## Results

Each setting was run only once. Errors are computed from the encoders and **do not include calibration error or gear backlash**.

| | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |
|---|---|---|---|---|---|
| Setting | P=16, old calibration | P=32, old calibration | P=32, new calibration + zero correction | as run 3, placed nearer the base | as run 4, with correction 0.75 |
| Mean error mm | 1.84 | 1.05 | 1.22 | 0.93 | 0.72 |
| RMS error mm | 2.22 | 1.22 | 1.48 | 1.06 | 0.82 |
| Maximum error mm | 9.07 | 4.75 | 6.63 | 3.39 | 3.19 |
| Vertical RMS mm | 1.74 | 0.92 | 1.15 | 0.66 | 0.51 |
| Contour RMS (shape only) mm | 2.04 | 1.07 | 1.34 | 0.91 | 0.68 |
| Time above 5 mm, s | 1.74 | 0 | 0.12 | 0 | 0 |
| Highest current of one servo, A | 0.47 | 0.52 | 0.42 | 0.37 | 0.43 |
| Log | `run1_p16.npz` | `run2_p32.npz` | `run3_p32_newcal.npz` | `run4_p32_newcal_near.npz` | `run5_p32_newcal_near_corr.npz` |

- Raising P from 16 to 32 clearly reduced the error, in the direction the simulation predicted.
- Run 4 has a smaller error than the first three, but this **does not prove that the new place caused it**: runs 2 and 3 used the same place and their RMS still differed by 0.26 mm. Three passes at each place would be a more reliable comparison.
- Run 5 used the proportional correction and has the smallest error, by about as much as the simulation predicted. A single pass is not proof, so a repeated test followed, see "Repeated test of both methods".
- In all five runs there was no shaking, no safety stop, no rejected reading and no late control cycle.

**Why the lines are jagged:** mainly static friction in the joints. A joint sticks, the target moves on, and the joint then jumps by about 0.5°. Control loop jitter is about 0.1 ms and is not the cause. Gear backlash cannot be seen from the encoders.

## Final parameters

| Item | Value |
|---|---|
| P / I / D | P=32 while drawing (servos 1 to 5 only), back to 16 afterwards; I=0, D=32 |
| Controller | proportional correction 0.75 (default); the original controller is `--corr 0` |
| Control cycle | 20 ms |
| Joint speed limit | 0.25 rad/s |
| Height above the table | 8 cm |
| Zero correction | shoulder lift −1.91°, elbow −7.17° (used in the program only, never written to the servos) |
| `standard` place (old setting) | bottom edge at x = 0.22 m, about 15.5 cm from the front edge of the base plate, gripper tilted 45° forward |
| `near` place (default) | bottom edge at x = 0.17 m, about 10.5 cm from the front edge, gripper tilted 20° forward |

x is in model coordinates, where the front edge of the base plate is at x = 64.6 mm. The front-back position of the house is uncertain by about 1–2 cm, see "Zero correction".

At the `near` place, wrist flex comes closest to its calibrated limit. The smallest margin reached in run 4 was 16.3°.

## Running it safely

### Installation

Run all commands from the project root. The meshes of the official arm model (16 MB) are downloaded from a pinned commit and checked.

With the `lerobot` Conda environment active (Python 3.12), create a separate one for drawing:

```bash
python -m venv .venv
```
```bash
.venv/bin/python -m pip install -r src/skills/house_drawing/requirements.txt
```
```bash
.venv/bin/python src/skills/house_drawing/so101_house_sim/fetch_model.py
```

Calibration runs in the LeRobot environment instead (`conda activate lerobot`) and needs its Feetech extra, `lerobot[feetech]==0.7.1`.

Set `FOLLOWER_PORT` to the follower's `/dev/serial/by-id/` path, as described in the [README](../README.md#hardware-configuration). On Linux there is deliberately no default: `/dev/ttyACM0` can be the leader. On Windows the default is `COM4`.

**The real arm was only tested on Windows**, with the code before it was moved here. On Ubuntu only the simulation and the tests have run. On Windows use `.venv\Scripts\python` instead of `.venv/bin/python`. The repeated test (`series.py --go`) only works on Windows.

### Before you start

- Stay next to the arm and be **able to cut the power at any moment**.
- The arm rests in a pose that supports itself, with the gripper tip lightly touching the table.
- The space around the arm and in front of the base is clear, and nothing lies under the gripper.
- **People and pets stay out of the arm's reach** for the whole run, including the pauses between passes of a series.
- The cables to the wrist and gripper have slack and cannot get caught between the gripper and the base. The simulation does not include cables.
- **The arm falls when torque is switched off** unless it is in a pose that supports itself. On a problem the program keeps torque on and holds its position.
- **Check all of this again before every run**; a check from an earlier run does not count.

### One pass

First run it without `--go`. It reads the arm's position, simulates and checks the path, and never moves the arm:

```bash
.venv/bin/python src/skills/house_drawing/real_arm/draw_real.py --p 32
```

If the checks pass, add `--go`. `--tag` names the log and must not exist yet. New logs and pictures go to `outputs/house_drawing/`, which is not in Git:

```bash
.venv/bin/python src/skills/house_drawing/real_arm/draw_real.py --go --p 32 --view --tag my_run
```

The defaults are the `near` place and correction 0.75, and the program shows the active settings when it starts. Always write `--p 32`: without it the servos keep their own P=16, and the new settings were not tested with that.

**To go back to the old settings** (original controller, original place), add this to both commands above:

```text
--place standard --corr 0
```

The two options also work separately: `--corr 0` only restores the original controller, `--place standard` only the original place. The correction has not been tried on the real arm at the `standard` place.

The program lifts the arm, makes small ±2° test motions, draws the house and returns to the starting pose, in about 95 seconds. If it detects shaking or another fault, it stops and keeps torque on.

**When torque goes off after a run:**

- After a normal finish, with P back at 16 and all five joints back in the pose confirmed to support itself (within about 1°), the program switches torque off and reads it back.
- After a stop, an early end or in any other pose, **torque stays on**. Hold the arm or make sure it rests safely, then switch it off by hand.

The pose is stored as `REST` in `real_arm/release.py` and only fits this arm with its present calibration and table. With another arm, calibration or table, first confirm that the arm stays up without power, then change the value.

To switch torque off by hand:

```bash
.venv/bin/python src/skills/house_drawing/real_arm/release.py
```

If the program was killed, P may still be 32. Restore it with:

```bash
.venv/bin/python src/skills/house_drawing/real_arm/restore_gains.py
```

### Without the arm

Draw in the simulation:

```bash
.venv/bin/python src/skills/house_drawing/so101_house_sim/run_sim.py --view
```

Recompute the table above and redraw the comparison picture:

```bash
.venv/bin/python src/skills/house_drawing/real_arm/compare.py
```

Run the tests, about 2.5 minutes. They cannot open a serial port. The calibration test is skipped unless LeRobot is installed in the same environment:

```bash
.venv/bin/python -m pytest
```

### What the Chinese messages mean

The programs print in Chinese. These are the messages you may need to act on:

| Message | Meaning |
|---|---|
| `规划通过` | The path check passed |
| `小幅试动通过，没有发抖` | The small test motions passed without shaking |
| `结果： 正常完成，已放回原姿势` | Finished normally, arm back in its starting pose |
| `已停止，保持位置` | Stopped on a fault; torque is on and the arm holds its position |
| `没有开扭矩` / `不动真机` | Refused to start; torque was not switched on |
| `有舵机扭矩已经开着，先不动` | Torque is already on; run `release.py` first |
| `已回到休息姿势，扭矩已关并读回` | Back in the resting pose; torque is off and was read back |
| `扭矩保持开着：…` | Torque was left on; the reason follows (not finished normally, P not restored, or not in the resting pose) |
| `指尖没有撑在桌面上，扭矩保持不变` | The fingertip is not resting on the table, so torque was left as it is |

## Calibration

The arm was recalibrated on 2026-12-23. Angles are the full range of each joint; the zero shift is new minus old.

| Joint | Old range | New range | Zero shift |
|---|---|---|---|
| shoulder_pan | 233.7° | 230.9° | +1.01° |
| shoulder_lift | 210.5° | 209.8° | +0.66° |
| elbow_flex | 195.0° | 194.9° | +0.04° |
| wrist_flex | 204.7° | 204.9° | −0.04° |
| wrist_roll | fixed 0–4095 | fixed 0–4095 | −5.54° |
| gripper | 128.9° | 127.2° | −3.56° |

Shoulder lift and elbow hardly changed, so there was nothing much wrong with the old calibration.

### Using the new calibration with LeRobot on Ubuntu

The calibration is stored both in the servos and on the computer, and the two must match. The servos already hold the new one; the computer needs [follower.json](experiments/house_drawing/calibration_new_2026-12-23_0100/follower.json).

1. Find LeRobot's calibration file with `python3 src/skills/house_drawing/real_arm/find_calibration.py`, which only reads. The file marked OLD is the one to replace. In version 0.7.1 the default is `~/.cache/huggingface/lerobot/calibration/robots/so_follower/<id>.json`, where `<id>` is the `--robot.id` you run with. Other versions may use a different folder name.
2. Back up the existing file, then copy the new one there under the same name, `<id>.json`.
3. If LeRobot reports a mismatch when connecting (`Press ENTER to use provided calibration file … or type 'c' …`), **do not press Enter yet**. Enter writes the computer's file into the servos; if that is the old file, it overwrites the new calibration. Make sure the file has been replaced, then press Enter. If you already pressed Enter with the old file, nothing is lost: support the arm, replace the file and connect again; Enter then writes the new calibration back.

Datasets recorded or models trained with the old calibration will be off by the zero shifts above when used with the new one. The old calibration can be restored if needed (this writes the calibration and limits back and switches torque off, so hold the arm first):

```bash
.venv/bin/python src/skills/house_drawing/real_arm/restore_calibration.py
```

### Recalibrating later

1. Back up the current calibration to a new folder:

```bash
.venv/bin/python src/skills/house_drawing/real_arm/backup_calibration.py docs/experiments/house_drawing/calibration_backup_new
```

2. Run the calibration and move the joints by hand as prompted. Torque stays off throughout, so support the arm:

```bash
python src/skills/house_drawing/real_arm/calibrate_follower.py docs/experiments/house_drawing/calibration_backup_new
```

3. Finally touch the table at 7 points. If this is interrupted, run `real_arm/touch_check.py` on its own.
4. Set `NEW_CAL` in `real_arm/paths.py` to the new folder. The zero correction has to be checked again with the new table points; **do not reuse the values above**.

What the prompts ask for:

| Prompt | What to do |
|---|---|
| `第 1 步` | Press Enter, then within 10 seconds hold the arm in the pose shown in [middle_pose.png](../assets/images/house_drawing/middle_pose.png) and keep still |
| `活动爪确实在正上方吗` | Is the moving jaw really on top? Type `y` if so, or press Enter to pose the arm again |
| `第 2 步` | Move one joint at a time to both hard stops; stop on contact, don't force it |
| `第 k 遍，准备好后按回车开始` | Pass k: press Enter to start, move the joint to both ends, then press Enter again. At least two passes that agree |
| `只有 …°，有一端没推到底，再来一遍` | One end was not reached, repeat |
| `正前方 / 左前方 / 右前方，近处 / 中间 / 远处` | Touch the table straight ahead / front left / front right, near / middle / far; hold still and press Enter |
| `没有完成 … 正在写回旧标定` | Not finished; the old calibration is being written back |

Ctrl+C quits at any time and writes the old calibration back.

## Zero correction

The calibrated zero is the middle of each joint's range, which is not exactly the model's zero. Touching the table at 7 points with the fingertip gave computed heights 17.1 mm too low on average, with 17.9 mm between the highest and lowest. Several explanations compared, RMS in mm:

| Explanation | Error predicting 2 left-out points | Error on the old calibration's 5 points |
|---|---|---|
| No correction | 18.2 | 25.9 |
| **Shoulder lift + elbow (used)** | **1.9** | **1.7** |
| Elbow only, −9.8° | 2.1 | 2.1 |
| Table tilted by 5.3° | 2.5 | 3.0 |
| Shoulder lift only, −6.9° | 4.7 | 2.7 |
| Gripper length | 6.5 | 10.1 |
| Constant height offset | 7.3 | 10.4 |

The distance from the front edge of the base plate to the gripper tip was then measured with a ruler: 220 mm. The explanations predict: elbow 209, shoulder lift + elbow 204, shoulder lift 191, tilted table 175.

So the offset is mostly in the elbow, about 7–10°. Another 10–16 mm remain unexplained, which leaves the front-back position of the house uncertain by about 1–2 cm. This matters little in the air; drawing at an exact position would need two more distances, one near and one far.

## Place of the house

The place was searched with a simulation that includes static friction. `near` lowered the RMS from 1.28 to 1.06 mm and was better in all 40 fresh random conditions, by 17% on average. The RMS of real run 4 was also 1.06 mm, but that is a single pass, see "Results".

## Delay measurement and algorithm improvement

**Conclusion:** the servos' actual delay is only about 9 ms. It is not the main cause of the jagged lines; static friction is. Sending the target ahead does not help. The most useful change in simulation is a proportional correction on the joints, with a suggested strength of 0.75. In a repeated test on the real arm (3 complete pairs) it lowered the contour error by about 28%, see "Repeated test of both methods". It is now the default; `--corr 0` switches it off.

### Measured delay

Measured on the real arm on 2026-12-23 with P=32, clear of the table, moving one joint at a time by about 2°. Brackets give the range of the middle half of the data.

| Item | Pan | Shoulder lift | Elbow | Wrist flex | Wrist roll |
|---|---|---|---|---|---|
| Servo starts on the new target, ms (24 each) | 8.9 [7–10] | 8.6 [7–10] | 8.8 [7–10] | 8.7 [7–10] | 9.9 [8–11] |
| Servo starts to push, ms (36 each) | 8.6 [2–14] | 5.4 [2–9] | 8.2 [2–9] | 8.8 [8–12] | 8.6 [7–12] |
| Starts moving after a 16-tick (1.4°) step, ms (12 each) | 54 [50–55] | 51 [49–53] | 64, 10 did not move | 52 [50–53] | 50 [47–51] |
| 8-tick (0.7°) steps that did not move the joint | 0 / 12 | 1 / 12 | 10 / 12 | 8 / 12 | 0 / 12 |
| Delay while moving, ms (8 ramps) | 5.0 [2–8] | 8.8 [7–9] | 1.2 [1–2] | 5.0 [2–8] | 1.8 [2–4] |

- **Communication is fast:** about 0.4 ms to read one servo and 1.5 ms for all five.
- **It takes about 50 ms to start moving, but most of that is not delay.** The servo moves its internal target at the speed limit (about 500 ticks/s, set by this program), and the joint only moves once the force exceeds static friction.
- **The elbow sticks most:** its target has to lead by about 18–22 ticks before it moves, against about 6–19 for the other joints.
- **What could not be separated:** position and load are only updated every few milliseconds, so differences of a few milliseconds are not reliable. The lag while moving is mixed with friction, and with gravity for the elbow and shoulder lift, so it cannot be counted as delay.
- The earlier estimate of 20–40 ms from the drawing logs was wrong.

In the first four real logs the gripper tip lagged along the line by −2 to −13 ms on average, meaning it did not lag, because the controller already makes up for it. The contour RMS, which looks only at the shape and not the timing, is 2.04, 1.07, 1.34 and 0.91 mm.

### Changes compared

The friction model was refitted with the measured delay (fitted on runs 1–3, checked on run 4, joint positions off by about 1.7–3.0 ticks). It also roughly predicts how far the joints moved in the step measurement, but it **underestimates the elbow's static friction**, so the comparison was repeated with 1.5 times the elbow friction. Contour RMS in mm, near place, P=32, 16 random conditions:

| Change | Quasi-static model | Dynamics model | Dynamics model, 30 ms delay |
|---|---|---|---|
| Present | 0.91 ± 0.16 | 1.20 ± 0.14 | 1.27 ± 0.12 |
| Target 20 ms ahead | 0.93 ± 0.17 | 1.21 ± 0.15 | 1.30 ± 0.15 |
| Correction 0.5 | 0.76 ± 0.14 | 0.96 ± 0.11 | 1.08 ± 0.11 |
| **Correction 0.75 (suggested)** | **0.73 ± 0.14** | **0.86 ± 0.09** | **1.04 ± 0.08** |
| Correction 1 | 0.69 ± 0.13 | 0.82 ± 0.10 | 1.00 ± 0.07 |
| Correction 0.75 + 10 ms prediction | 0.71 ± 0.15 | 0.79 ± 0.08 | 0.98 ± 0.09 |

- Correction 0.75 lowers the contour error by about 20–27% and the jaggedness by about 12–20%, with 3–4% more peak torque. With 1.5 times the elbow friction the error still falls by 24%.
- At 30 ms delay the error still falls by 17%, but jaggedness rises by about 14%.
- Strength 1 was not chosen because it swings back and forth in simulation at 40 ms delay.
- Prediction was not chosen because it adds almost nothing in the quasi-static model.

Tried earlier and not adopted: constant speed along the lines, rounded corners, drawing twice as fast, friction compensation from the planned direction, small dither, and inverse kinematics plus a slow integral. Learning from the previous pass is not suitable either, because most of the error does not repeat.

### One pass on the real arm

Run 5 used correction 0.75 and was otherwise the same as run 4:

| | Run 4 | Run 5 | Change | Predicted |
|---|---|---|---|---|
| Contour RMS mm | 0.91 | 0.68 | −26% | −20 to −27% |
| Jaggedness mm | 0.74 | 0.63 | −15% | −12 to −20% |
| Maximum error mm | 3.39 | 3.19 | −6% | |
| Mean elbow error | 0.159° | 0.134° | −16% | |
| Time standing still (mean of five joints) | 53% | 52% | almost none | |
| Jump size (median, ticks) | 5–6 | 4–6 | slightly smaller | |

There was at most 1 swing within one second; the stop threshold is 5. Temperature changed by no more than 1°C.

One pass shows that it works normally on the real arm and does not shake. It **does not prove that the error is really smaller**: runs 2 and 3 used the same controller and their RMS differed by 0.26 mm, about as much as here (0.24 mm). That is why the repeated test below was done.

`real_arm/compare45.py` recomputes this table.

The code is in `src/skills/house_drawing/real_arm/algo/`. To reproduce the table:

```bash
.venv/bin/python src/skills/house_drawing/real_arm/algo/comp.py dyn
```

Use `qs` instead of `dyn` for the quasi-static model. The program below measures the delay again. Without `--go` it only runs the checks; with it the arm moves for about 3.5 minutes, under the same safety rules as a drawing:

```bash
.venv/bin/python src/skills/house_drawing/real_arm/delay_measure.py
```

### Repeated test of both methods

2026-12-23, same place and calibration, P=32, in pairs with a random order. The order, stop limits and evaluation were fixed before any drawing and are written in `real_arm/series.py`. Runs 4 and 5 are left out because the plan was based on them.

The plan was 5 pairs, 10 passes. **The series stopped by itself after 7 passes**, so only 3 pairs are complete. It stopped because the arm was touched from outside during the countdown to pass 8: the shoulder lift reading changed by about 6 ticks (0.5°), above the limit of 4. The arm did not sag by itself, and the check worked as intended.

| Pass | Pair | Method | Contour RMS mm | Time-based RMS mm | Max mm | Jaggedness mm |
|---|---|---|---|---|---|---|
| 1 | 1 | original | 0.900 | 1.067 | 3.09 | 0.759 |
| 2 | 1 | correction 0.75 | 0.692 | 0.837 | 3.44 | 0.612 |
| 3 | 2 | correction 0.75 | 0.744 | 0.893 | 3.22 | 0.661 |
| 4 | 2 | original | 1.056 | 1.210 | 3.96 | 0.790 |
| 5 | 3 | correction 0.75 | 0.715 | 0.862 | 3.32 | 0.608 |
| 6 | 3 | original | 1.013 | 1.192 | 5.39 | 0.775 |
| 7 | 4 | correction 0.75 | 0.731 | 0.870 | 3.22 | 0.616 |

From the 3 complete pairs (pass 7 has no partner and is not included):

| Measure | Difference (new − original) mm | 95% confidence interval | Change |
|---|---|---|---|
| **Contour RMS (main measure)** | −0.273 | −0.414 to −0.132 | −28% |
| Time-based RMS | −0.292 | −0.426 to −0.159 | −25% |
| Maximum error | −0.820 | −3.819 to +2.179 | −20% |
| Jaggedness | −0.148 | −0.195 to −0.101 | −19% |

- **The contour error is smaller:** the interval of the main measure is entirely below 0, which meets the rule set beforehand for "the new method is better". With fewer pairs than planned, the conclusion is weaker than it would be with 5.
- **The maximum error shows no clear difference.**
- None of the 7 passes shook (at most 1 swing within one second), and there were no bad readings or late cycles. The highest current of a single servo was 0.42 A and the highest temperature 29°C.
- This holds only for this arm, this place and this path. The error is computed from the encoders, not measured from outside.

To recompute it:

```bash
.venv/bin/python src/skills/house_drawing/real_arm/series_eval.py series1
```

To draw the 3 remaining passes, use `--name series1 --first 8 --go`; the order and limits stay the same. A new series needs a name that has no record yet. To run such a test again (without `--go` it only runs the checks; with it the arm draws pass after pass for about 20 minutes, under the same safety rules as a single drawing, and **nobody may reach in between passes even though torque is off**):

```bash
.venv/bin/python src/skills/house_drawing/real_arm/series.py --name series2
```

Pressing the space bar in the black window or the live trace window stops it: at once during a countdown, or after the current pass while drawing.

## Motor 6 voltage

**Conclusion:** the supply of motor 6 is basically normal and no hardware needs replacing. The occasional low voltage is almost certainly a single misreading by the servo. The exact cause was not found, and it was not confirmed with an oscilloscope.

**How it was investigated:**

- Starting point: an analysis by Codex concluded that motor 6 had low voltage. In actual use the gripper never lost force, never stopped midway, and the program was never interrupted.
- The supply is 5 V 4 A. All six servos have voltage limits of 4.0 to 8.0 V.
- At rest motor 6 usually reads about 5.2 V and occasionally 3.6 V. With motor 6 unplugged, motor 5, then last in the chain, read as low as 3.7 V, so motor 6 itself is not the problem.
- Overturned conclusion 1: at first the cable, connector, supply or control board was suspected. Swapping the cable and using another supply of the same model did not help, and the leader arm shows the same behaviour.
- Overturned conclusion 2: later it was attributed to bulk reads or a busy bus. With motor 6 reconnected, it also occurred when reading motor 6 alone:

| How it was read | Readings below 5 V |
|---|---|
| Motor 6 alone | 15 / 6346 |
| While also reading motor 1 frequently | 9 / 6345 |
| All six in one bulk read | 9 / 6345 |

- In about 19,000 readings every low value was isolated, never two in a row.
- There was no sustained drop during small motions or while the gripper was clamping; total current peaked at about 0.7 A. Temperature jumps in the same way: motor 3 once went from 26°C to 56°C and straight back.
- Not tested: the voltage during large motions or while gripping something heavy.

**What programs should do:** raise an alarm only after about 5 abnormal voltage or temperature readings in a row, and do not lower the servos' voltage limit.

## Overturned conclusions

- **"The offset of about 10° comes from the old calibration, so recalibrate": wrong.** Recalibration moved the shoulder lift zero by only +0.66° and the elbow by only +0.04°; the offset is still there.
- **The first ruler table (27 / 25 / 24 cm): wrong.** It took the front edge of the base plate as x = 0, but it is at 64.6 mm. The correct numbers are under "Zero correction".
- **"The command delay is 20–40 ms": wrong.** That was inferred from the drawing logs; measured directly on the arm it is only about 9 ms.
- **"The table points must agree within 15 mm before moving the real arm": replaced.** The spread before run 1 was 18.5 mm, above that threshold. It was replaced by a check of fit residuals and leave-one-out errors, because the spread cannot tell a zero offset from measurement error.

## Still open

- The effect of the place needs several passes at each place to confirm.
- 10–16 mm of the zero correction remain unexplained.
- The lines are still jagged, because of static friction. The repeated test of the proportional correction completed only 3 of 5 planned pairs, and only at the `near` place.
- Nothing was measured externally, so the true error of the gripper tip is unknown.
- It has never been run with a pen.

## Files

Code, in `src/skills/house_drawing/`. The programs print in Chinese.

| Location | Content |
|---|---|
| `real_arm/draw_real.py` | Main program: planning, simulated check, real run |
| `real_arm/arm.py`, `shake.py`, `live_view.py` | Serial communication, shake detection, live window |
| `real_arm/paths.py` | All paths and the serial port |
| `real_arm/release.py`, `restore_gains.py` | Switch torque off, restore P |
| `real_arm/backup_calibration.py`, `calibrate_follower.py`, `touch_check.py`, `restore_calibration.py`, `find_calibration.py` | Calibration |
| `real_arm/zero_models.py`, `zero_fit.py`, `joint_fit.py`, `xy_uncertainty.py` | Zero correction; `zero_fit_old.py` is the version for the old calibration |
| `real_arm/friction_sim.py`, `place_*.py`, `margin_check.py` | Friction simulation, place search, limit margins |
| `real_arm/delay_measure.py` | Measures the servo delay |
| `real_arm/series.py`, `series_eval.py` | Repeated test of both methods and its evaluation |
| `real_arm/algo/` | Algorithm comparison: friction model, simulation, the changes tried |
| `real_arm/compare.py`, `compare45.py`, `analyse2.py`, `replay_view.py` | Analysis and replay of the logs |
| `so101_house_sim/` | The simulation version, ported from the ROS 2 script `robot_control.cpp` |

`so101_house_sim/model/` holds the arm model from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) under Apache 2.0, with its licence.

Data, in `docs/experiments/house_drawing/`: the logs of the five runs, the repeated test (`series1*`), the delay measurement (`delay_1.npz`) and both calibrations. The run logs were compressed again without loss. The live window pictures are not included; `replay_view.py` makes them again from the logs.

Tests are in `tests/house_drawing/`.
