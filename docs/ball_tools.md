# Ball-collecting agent: design summary

Short English version. The full note, with all reasons and test tables, is in Chinese: [ball_tools.zh-CN.md](ball_tools.zh-CN.md).

A planner puts three balls into a box with an SO-101 arm. It can only call four tools: `observe`, `pick_and_place(color)`, `go_home` and `stop`. The planner is a fixed set of rules for now: go home, pick, check with the camera, retry up to three times, or ask a person.

- **The tool owns the control loop.** The grasp model (ACT) only proposes the next target, so time limits, stopping and error handling are written once.
- **"The model finished" is not success.** The tool looks at the picture again and checks the gripper. It can also answer `uncertain`.
- **The camera is the state.** There is no state file, so a restart cannot pick a ball that is already in the box.
- **Only a person can unlock** the arm after a stop or a hardware fault.

## Why the second ball failed

On 2026-12-24, in three runs with three balls, the first ball always worked and the second never did. The arm hovered or moved back and forth until the time limit or until it was stopped.

**Main cause: a ball already in the box makes the model stall.** The 19 recordings checked all start with an empty box. A ball appears there only after it is placed, just before the arm goes home. The model probably learned "ball in the box means done".

**Evidence:**

- The recorded frames were given to the model again with one thing changed at a time. With only the box replaced by an empty one, the planned movement over the next 3.3 s grew from 2-5 degrees to about 20 degrees in the hovering frames.
- The start pose of the first pick made no difference. Putting the first ball back on the mat made almost none. The ring was on the right ball.
- `run_marked.sh` uses the same model. It worked twice that day with balls in the box, so the effect varies.

**A second, separate problem:** the model sometimes closes beside the ball. In the formal test, with an empty box, 6 of 18 tries missed. This is not fixed; the agent can only retry.

**Fix:**

1. [empty_box.py](../src/robot/empty_box.py) paints balls that were already in the box out of the picture the model sees. A newly placed ball and the arm stay visible. Ball finding and success checks still use the original picture.
2. A try ends after 40 s if the arm holds no ball and has not reached the box.
3. The gripper closes after the arm is home, as in the recordings.

## Result on the real arm

One run on 2026-12-24 at 16:59 with commit 126a18a:

| Order | Ball | Already in the box | Result | Tries | Time |
| --- | --- | --- | --- | --- | --- |
| 1 | Pink | nothing | in the box | 1 | 35.6 s |
| 2 | Blue | pink | in the box | 1 | 30.5 s |
| 3 | Green | pink, blue | in the box | 1 | 34.1 s |

The run took 106 s in all, and every position the program reported matches the video. Only the first change was used: there was no retry or early end, and the gripper was already closed at each start.

**This is one successful run, not a success rate.** Retrying after a real miss has not yet worked on the arm.
