# Ball-collecting agent: design summary

Short English version. The full note, with all reasons and test tables, is in Chinese: [ball_tools.zh-CN.md](ball_tools.zh-CN.md).

A planner puts three balls into a box with an SO-101 arm. It can only call four tools: `observe`, `pick_and_place(color)`, `go_home` and `stop`. The planner is a fixed set of rules for now: go home, pick, check with the camera, retry, or ask a person.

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

## Check before closing, and retries (2026-12-26)

The wrist-camera check from `~/three_balls` now sits between the model and the arm, with the model `act_marked_v2` at step 100000. It moves the hand if the ball is not between the fingers, closes, and judges whether the ball is held.

- **One owner for retries.** After an empty closing the check only opens, lifts, goes home and reports `not_grasped`. The planner decides. Each new try finds the ball again, draws a new ring and paints out the balls in the box again.
- **Qi's rules** ([retry.py](../src/agent/retry.py)): not picked up and still inside the trained area: up to three retries. Outside the area, at a safety limit, unclear, or beside another ball: ask a person. Own rules go into [my_rule.py](../src/agent/my_rule.py); neither place can override the safety cases.
- **Balls in the box still stall the new model.** In a recorded stall it planned 6-9 degrees of movement; with the ball painted out, 51-57 degrees.
- **Empty closings:** in 74 recorded first closings without the check, all 22 misses were recognised and 5 of 52 held balls were called empty. The position limits were widened by 12 pixels because of that, on the same data.
- **Turning the hand by 90 degrees for touching balls** is not built. The joint has room, but the hand is tilted beyond about 26-30 cm from the base, so one finger would reach the table first.

**First run on the arm** (2026-12-26 15:52, blue ball only, pink already in the box, step mode): in the box on the first try, 44.5 s. The model stopped with the ball outside the fingers; the check went over the ball and grasped it. No retry was needed.

**Three balls with the check** (15:55, step mode): all three in the box on the first try, 99 s. The check moved the hand in two small steps for blue and let pink and green close at once. The test option `--miss-first` closes above the ball on purpose (off by default). In one run on the arm (16:04) the agent recognised the empty closing, went home, drew a new ring and grasped the ball on the second try. Two misses that were not on purpose came up in the success-rate test; both balls were grasped on the second try. These are single successes, not a success rate.

## Success-rate test

Ten rounds of three balls, a new layout each round, no step mode: `scripts/run_round_test.sh`, code in `scripts/evaluation/round_test/`. The definitions were fixed before the first round (`rules.py`): balls put away after a retry count; asking for help, a lost camera or a helping hand is a failure; a round disturbed from outside (someone bumps the table, a power cut) is repeated and stays on record, even if it had succeeded. Code, model, layouts and definitions are hashed at the freeze and checked before every round.

**Result (2026-12-26, commit 7215101; rows in `docs/experiments/round_test/2026-12-26.csv`)**

| | Result | 95% interval (Wilson) |
|---|---|---|
| Rounds with all three balls put away | 9/10 | 60% to 98% |
| Balls put away | 29/30 | 83% to 99% |
| Balls put away on the first try | 27/30 | 74% to 97% |

Retries saved two balls; without them at most 7 of 10 rounds would have succeeded. One stop to ask for help, no repeated rounds, no camera loss. The check moved the hand before 8 of 31 closings (7 held). A round took 100 s on average.

- **The failure** (round 7, green, middle distance): the policy stopped about 2 cm off, with a finger resting on the ball. The ball was visible, but the finger covered part of it, the remaining shape was not round enough for the detector (0.56 to 0.59, limit 0.62), and the agent stopped and asked. The gripper never closed.
- **The two empty closings** had the ball deepest between the fingers of all 31 (x about 509 px; the check allows up to 517). Found after the fact, so it needs checking on older recordings before any change.
- **Limits:** the round is the unit. Balls within a round share light, camera and run, so the per-ball interval is too narrow. Balls were at least 6 cm apart, inside the recorded area, on one table with one light. There was no comparison arm. After any code change the result no longer describes the new version.

## After the test (branch `feat/covered-ball`, not run on the arm yet)

The 9/10 belongs to the tag `round-test-2026-12-26`. Two changes since, from recordings and simulation only:

- **A partly covered ball is recognised.** If no round spot is found and the gripper is open, a circle is fitted to the visible edge; it counts only if the missing part shows a finger and the circle lies inside the picture. Near an open gripper the ball is now found in 99.5% of 7886 searches instead of 98.6%. All 45 separate moments added in the 155 tries used for tuning were real balls, and so were the 11 in 185 teaching recordings that were not used for tuning (one circle was off centre). Replaying the failed round, the check now decides to go over the ball instead of stopping.
- **A ball deep between the fingers is corrected first** (x above 505 px, was 517). Above 505 the grasp held 2 of 5 times, between 490 and 505 it held 24 of 25. The hint came from the test itself and five cases are few, so the evidence is weak.

**Second test, prepared, not frozen:** new layouts in `plan_2.json`, same rules, results kept apart in `outputs/round_test_2`. Free space is getting short, so layouts differ from all earlier ones by at least 1.7 cm per ball on average (2 cm in the first test). `run_round_test.sh 第7轮` first repeats only the ball that failed, step by step.

**The front camera was adjusted slightly before the second test** (2026-12-26, evening) and the program changed too, so the two results are reported apart and must not be pooled into 20 rounds. `pressed.py` additionally counts how often a finger lay on the ball (more than 1 cm off) and how often the check saved it: 3 and 2 in the first test. It does not affect success or failure.

### Second test: stopped after 7 rounds, no official success rate

Ten rounds were planned, 7 were run, 4 succeeded (rounds 2, 3, 4, 6). The three failures were understood and call for program changes, so Qi decided not to run the last three. **The decision to stop was made after seeing results, so 4/7 is not a success rate and must not be pooled or compared with the 9/10.** Tested version: tag `round-test-2`. Rounds: `docs/experiments/round_test/2026-12-26_test2_stopped.csv`.

- Round 1: the pink ball slid towards the root of the gripper while it closed and was squeezed out, twice; the second time it left the mat. Qi put it back by hand, which counts as a failure.
- Round 5: the policy hovered next to the green ball and never opened the gripper, four times in the same way.
- Round 7: the blue ball was in the box, but the program never noticed it was done. It required one joint to have moved more than 40 degrees from home, and the largest was 39.3. (The raw record says the ball was not in the box; the video shows it was.)

None of the three could be traced to the new changes. **Safety:** twice a hand was near the arm while it was powered. If a ball leaves the mat, stop the arm first.

### After the second test (branch `feat/stuck-and-done`, never run on the arm)

Checked with recordings, simulation and the model run offline.

- **The policy hovering at home (round 5)** is reproducible offline: from the home pose it plans to stay, whatever small changes are made to the picture; from a raised arm it plans to go to the ball. A try now ends after 10 s if the fingertip never rose 3 cm and the gripper never opened (`stuck`), and the next try raises the arm first. Slowest normal rise so far: 5.1 s in earlier tries, 7.4 s in the recordings. Only the plan was checked, not a real grasp.
- **The ball sliding inwards (round 1):** in empty closings the ball was already deep when the fingers touched it. The limit `DEEPEST_PX` went from 505 to 495. Of 63 closings without a correction, x above 495 held 3 of 7, the others 53 of 56; after a correction 54 of 55 held. The limit was chosen on the same data. It would have caught the first slip of round 1, not the second.
- **Noticing that a ball is done (round 7)** is decided by `is_done`, written by Qi (`src/robot/my_done.py`): in the last 3 frames the ball is in the box and the arm has left it. On 56 recorded placements it fired every time and never before the gripper opened, including the blue ball of round 7. The older rule stays as a second way to finish.
- **The way home:** ending a grasp earlier left more of the way back to `go_home`, which came down too soon and slid low over the mat. It now lifts, travels to about 7 cm above home, and comes down there. Checked with the shape of the whole gripper, wrist and forearm (without cables) against 66 planned ball places: after `is_done` 14 places could be touched before, 2 now. Those two lie almost where the gripper rests at home, so new layouts must avoid them. It gets no closer to the box than before. Not yet run on the arm.
- **Second trial on the arm (three balls, not a score):** all three in the box at the first try; the green ball under the old way home did not move (less than 0.5 px). `is_done` was right three times. The hovering did not come back, so raising the arm first is still unproven on the arm.

### Third test (prepared)

Same rules, ten new layouts in `plan_3.json`, results in `outputs/round_test_3`. New limit: no ball where the gripper rests at home (x < 31.25, y from -2 to 6.25 cm). That limit was set after seeing the earlier problems, so the result holds only outside that place and is not pooled with the earlier tests. All ten rounds are to be run before looking at the score.

**Result (2026-12-26, all ten rounds):** 8 of 10 rounds, 28 of 30 balls at the first try, none saved by a retry. Both failures were a green ball near the base on the side away from the box, touched by the lower finger. Raising the arm first was never needed.

Near the base and away from the box (x < 34.5, y < 8.5) the first grasp with the check held 26 of 34, elsewhere 79 of 82 (p = 0.002, but the area was drawn after seeing the failures). The hand goes 0.6 cm too far there, 0.1 cm elsewhere. There are fewer recordings there (8.8 against 12.4 per 10 cm2). Colour is not the reason: changing only the ball's colour in 65 pictures moves the plan by 0.2 cm. That more recordings would help is a guess to be tested.
