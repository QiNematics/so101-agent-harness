# Three Balls into the Box: Imitation Learning

[中文版](three_ball_imitation.zh-CN.md)

**Goal:** the SO-101 follower puts the ball of the colour we name into the box: "Put the pink ball into the box", and the same for blue and green.

**Where it stands on 23 December 2026:** a policy for pink alone (ACT) works on the real arm in part of the workspace. The policy that should listen to the colour (SmolVLA) is trained but **mostly ignores the named colour** in an offline test. It has not run on the real arm.

Times are Berlin time on 23 December. Episode indexes start at 0, so the 50th episode is index 49. The commits on this branch rebuild the order from file times and dated backups; see the [manifest](experiments/three_balls/manifest.md) for files, sizes, checksums and versions.

## Setup

| Part | Used here |
|---|---|
| Arms | SO-101 leader and follower, STS3215 servos, 5 V supply |
| Cameras | One on the wrist, one fixed opposite the arm ("front"). 640 × 480, MJPG, 30 fps |
| Scene | Black desk mat, a metal box, one pink, one blue and one green ball |
| Computer | Ubuntu 22.04, RTX 4080 16 GB, LeRobot 0.7.1 |
| Step limit | `max_relative_target` 15 for the joints, 100 for the gripper |

### Placing rules

- Mat: 22.2 cm from the desk edge, as measured by Qi, with its short side along the edge. The mat is not fixed, so check it before every session.
- Box: 5 cm from the short side and 13 cm from the long side of the mat, as measured by Qi. `layout_view.py` compares both with a stored reference picture (index 59).
- Before each episode: all three balls on the mat, box empty, arm in the rest pose, hands out of the picture.
- Balls: mostly 25 to 40 cm from the base axis and at least 5 cm from the box. The recorded range is 22.1 to 40.8 cm.
- For each layout, record all three colours. Put the ball back in its place and leave the box alone until all three are done.
- Release over the middle of the box, lift straight up, then return and stay still for about 2 s.

## Commands

Except for counting and training, these commands use the cameras or move the arm. Keep the power switch in reach and place both arms in a similar pose first.

```bash
conda activate lerobot071
```

```bash
cd ~/three_balls
```

Check mat and box (camera only, close the window before recording):

```bash
source env.sh && python layout_view.py
```

Record 8 layouts, 24 episodes in mixed colours, or a number of episodes in one colour:

```bash
bash record_mix.sh 8
```

```bash
bash record.sh pink 15
```

Count the episodes:

```bash
source env.sh && python count.py
```

Train ACT, and run it on the arm for at most 45 s:

```bash
bash train_act.sh
```

```bash
bash run.sh ~/three_balls/train/act_pink/checkpoints/last/pretrained_model --duration=45
```

Train SmolVLA. The script contains a hard stop at 22:20 for that evening; remove it for a normal run. The base models must already be in the Hugging Face cache.

```bash
bash train_smolvla.sh
```

`run.sh` always sends the pink instruction. For SmolVLA it also needs the camera name mapping `RENAME` from `env.sh`. That has not been tried.

In `record_mix.sh`, `n` starts the next episode. Press `q` only during the reset time, because an unfinished episode would be saved. Recording also starts by itself when the 60 s of reset are over.

## Timeline

| Time | Step |
|---|---|
| 04:27–12:48 | Scripts, comparison of both arms, camera paths |
| 13:15–13:18 | Trial recording of 5 episodes |
| 13:27–15:07 | 50 pink episodes (index 0–49) in several runs |
| 15:10–16:31 | ACT training |
| about 17:00–17:33 | Real-arm tests of ACT |
| 17:39–18:16 | Round 1: 10 blue, 10 green, 3 pink (index 50–72) |
| 18:23 | `record_mix`: colours in changing order |
| before 18:51 | Round 2: 24 episodes (73–96) |
| 19:00–19:30 | Round 3: 24 episodes (97–120), interrupted by a crash at 19:05 |
| before 19:57 | Round 4: 24 episodes (121–144) |
| 20:07–21:53 | SmolVLA training |
| 21:53–22:03 | Offline test of all four checkpoints |
| 22:09 | Decision on the next step |

## Data

145 episodes, 163,726 frames: 77 pink, 34 blue, 34 green. No usable episode had to be removed. From index 73 on there are 24 complete sets, each with the same layout in all three colours. All videos decode and match the number of data rows.

**Trial recording, set aside.** Only the 4th and 5th of 5 episodes were complete. One ran out of time, in one the arm did not move, and in one the ball was already in the box. The limits were raised from 30 s and 30 s to 45 s for an episode and 60 s for the reset.

### The box place gave the colour away

After round 1 a simple classifier guessed the colour from one cue that has nothing to do with colour. Chance is 33%.

| Cue, 73 episodes | Right | 95% limit for shuffled labels |
|---|---:|---:|
| **Box place** | **96%** | 47% |
| **Mat place** | **73%** | 46% |
| Start pose | 45% | 48% |
| Brightness | 38% | 48% |
| Layout of the three balls | 35% | 47% |

The colours had been recorded in blocks, and the box stayed nearly still within a block. A policy could use that instead of the text. We therefore changed the colour after every episode.

Box offset in cm from index 59, as (toward the camera, toward the box side):

| Episodes | Box offset |
|---|---|
| 0–49, pink (median) | −2.3, −0.6 |
| Round 1, blue / green / pink (medians) | 0.0, −0.2 / +0.3, +0.8 / +0.5, +0.6 |
| Round 2 | 0.0 to +0.3, −0.3 to +0.5 |
| Round 3, 97–108 | 0.0 to +0.1, −0.1 to 0.0 |
| Round 3, 109–114 | −1.3, −0.8 |
| Round 3, 115–120 | −0.7, −0.7 to −1.0 |
| Round 4, 121–133 | about −1.6, −0.4 |
| Round 4, 134–144 | about −1.3, −0.7 |

The box was moved back toward the old pink place on purpose, to break the link. It came within 0.6–0.7 cm in round 4.

Guessing the colour from the box place (two classifiers, with their limits):

| Episodes | Right | Limits |
|---|---|---|
| Round 2 alone | 38% / 33% | 38% / 42% |
| All 145 | 54% / 67% | 41% / 47% |
| Without 0–49 (95 episodes) | 36% / 45% | 39% / 43% |
| The same plus 10 old pink | 46% / 56% | 39% / 40% |

We left out index 0–49 for SmolVLA. That keeps 27 pink, 34 blue and 34 green episodes. The box and the mat still give a little away.

## ACT on pink

50 episodes, 50000 steps, batch size 8, 81 minutes. The training loss at 10000, 20000, 30000, 40000 and 50000 steps was 0.200, 0.125, 0.105, 0.089 and 0.079.

**On the real arm, as told by Qi:** the policy put the ball into the box in some attempts, but all four attempts with the ball in two places failed. **The success rate was not measured:** Qi concentrated on the failing places and retried there, and did not note every success. The gripper sometimes touched the box; Qi's own estimate is about two or three times in ten.

| Failed place | What we measured |
|---|---|
| Middle, far | 39.1 cm from the base. The farthest pink episode was at 38.5 cm |
| Near the box, close to the arm | 25.4 cm from the base, about 3 cm from the box. Only one episode within 3 cm |

A second test with 30 action steps failed at the same places. With the balls a little nearer the grasp worked, but the arm stayed at the box after the release.

- **Fact:** in the demonstrations the arm pauses after the release, with a median of 2.6 s completely still.
- **Fact:** in a simple simulation on recorded frames, 25 to 29 of 50 runs returned with 30 steps, and 48 or 49 of 50 with 100 steps.
- **Likely, not proven:** with 30 steps the policy plans again before it reaches the "leave" part. The 45 s time limit may also have played a part.
- **Decision:** keep the default of 100 steps.
- **Fact:** the demonstrations themselves released close to the box wall on the ball side. **Likely:** together with small errors of the policy this explains the touching.

## Crash at 19:05

All six follower servos stopped answering while an episode was being recorded. The USB adapter stayed connected. Qi found the loose power cable and plugged it in again. Only the unfinished episode was lost, and the dataset could be continued. A reading test of 3 minutes with the arm at rest had no failure in 5550 reads.

The wrist camera also dropped off the USB bus several times during the day, never during a saved episode. The cause is unknown.

## SmolVLA on three colours

Fine-tuned from `lerobot/smolvla_base` without index 0–49: 95 episodes, 101,874 frames, batch size 32, 16000 steps in 106 minutes. It used 10.1 of 16.4 GB of graphics memory for the whole card. The loss fell from 0.303 at step 200 to 0.041. After about step 11000 it hardly changed.

A first run with 40000 steps was stopped after about 200 steps, because the computer had to be free by 22:30.

### Offline test

Each checkpoint saw the same picture and noise with each of the three texts, on all 145 episodes with 4 seeds. We looked at where the predicted 1.67 s of motion ends. It says nothing about whether a grasp would work.

The arm usually starts moving only after about 2 s, and in the first second even the recorded human motion does not show the target (33% right, which is chance). We therefore also tested the frame just before the motion starts (human motion: 58%) and the frame 0.5 s later (73%).

Final checkpoint, 0.5 s after the start of the motion:

| Measure | Frames used in training | Frames not used (0–49) | Chance |
|---|---:|---:|---:|
| Heads for the named ball | 38% | 33% | 33% |
| Turns the right way when the text changes | 69% | 49% | 50% |

With a different colour in the text than the recorded one, on training frames, it went

- to the **named** ball in **24%**,
- to the **recorded** ball in **53%**.

With the recorded colour in the text it was right in 65%. Just before the motion starts, the picture was similar: 30% named and 42% recorded.

- **Fact:** the text changes the motion a little, but the scene and the arm pose decide more. On new frames there is no sign of colour choice.
- **Limit:** half a second into the motion, continuing toward the recorded ball is partly sensible. The frames 0–49 have the box in the old place, so they are also harder than normal new scenes.
- **Fact:** 8000, 12000 and 16000 steps score almost the same, 4000 is worse.
- **Guess:** too few layouts were recorded in all colours (24 sets), so the policy may have memorised scenes. We have not tested this.

## Decisions

| Decision | Why |
|---|---|
| Start with ACT and one colour | A simple first test of the whole chain |
| Keep 100 action steps | 30 probably made the arm stay at the box |
| Mix the colours within a layout | The box place alone gave the colour away |
| Leave out index 0–49 for SmolVLA | They hold only pink and the old box place |
| Mark the named ball in the picture and train on the existing data | Qi's choice at 22:09, after the offline test. **Nothing is built yet** |

## Limits

- One arm, one desk, one box, one day of recording.
- The real-arm result is Qi's description, not a measured series, so there is no success rate for ACT.
- Distances from the camera model are accurate to about 1–2 cm. Differences between episodes are more reliable.
- The checks looked at sampled frames, not at every frame of every video.
- The offline tests cannot replace a test on the real arm.

## Next step

Mark the named ball in the camera picture, in the training data as well as live, so that the policy only has to follow the mark. Then train again on the existing data, repeat the offline test and only then try the real arm. The text would then only choose which ball gets the mark. Whether this works is open.
