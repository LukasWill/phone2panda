# Why did the robot learn worse from my phone videos than from teleoperation?

The policy trained on my own phone recordings failed far more often than the same policy trained on
teleoperated demonstrations. This page is the record of how I found out why: nine hypotheses, the main ones
tested against a prediction written down before the run. The answer changed how I think about learning robot skills
from human video. The [README](../README.md#why-is-the-policy-trained-on-my-demos-worse-than-the-one-trained-on-teleoperation)
has the short version; this page has every step and all the evidence.

## In short

- **The problem.** Trained on demonstrations made from my 10 phone recordings, the robot put the bowl on the
  plate in **57%** of test episodes. Trained on 49 teleoperated demonstrations, the same policy succeeded in
  **97%**. Nothing else differed. Most failures were missed grasps: the robot never lifted the bowl.
- **What did not help.** Training only on my most consistent recordings, adding examples of recovering from
  small mistakes, and training three times longer all left the policy where it was or made it worse.
- **What found the cause.** Another success rate only told me *that* the grasps failed, not *how*. So I
  recorded where the gripper first closed in every test episode. In failed episodes it closed beside the bowl,
  about 7 cm from its centre and outside the rim (5.6 cm), then tried again 3-7 times, each time too far out.
  The height was right; the grasp was off to the side.
- **Why it happened.** The robot demonstrations copied how my hand approached the bowl: sideways, just above
  the rim, reaching the grasp point at a different moment in every recording. Teleoperated demonstrations come
  straight down onto the rim and close at almost the same moment every time. A sideways path just above
  the rim left the policy trained on my demos unsure when and where to close.
- **The fix.** Keep what my hand showed about the contact (where I gripped the rim, how I lifted and carried the
  bowl, where I put it down) and replace only the last stretch before the grasp with one simple rule: start
  8 cm above my grasp point and go straight down. With all 10 recordings, success rose from **57% to 98%**,
  level with teleoperation (97%). In a controlled comparison on 5 recordings where only the approach changed,
  it rose from **66% to 98%**, repeated with two training seeds.
- **What I learned.** The demonstrations themselves were fine: when the script replayed my copied motion,
  knowing exactly where the bowl was, the robot succeeded 95% of the time. But the policy, which learned from
  those same demonstrations and then had to act on its own from its camera images, succeeded only 66%. So a
  motion that works when it is replayed is not necessarily one a policy can learn. From a human video, take
  the contact, not the path the hand travelled to get there. And fix what the policy
  imitates before tuning how it learns.

![where the gripper first closes, per policy](../assets/where_gripper_closes.png)

*Each dot is one test episode, placed by where the gripper first closed, measured sideways from the bowl's
centre line; a cross is a failed episode. The grey line is the rim. The policy trained on my copied approach
(blue) often closes outside the rim and fails there. With the planned approach (green), it closes inside the
rim, like the policy trained on teleoperation (grey). The fingers open about 8 cm, so closing slightly outside
the rim can still work.*

## Words used on this page

- **Teleoperated demonstrations (teleop):** a person steers the robot through the task. Here: the 49 official
  LIBERO demonstrations of "put the bowl on the plate".
- **My demos:** robot demonstrations made from my phone recordings. A scripted **teacher** executes the plan
  taken from each recording in many slightly different scenes, and the simulator keeps only the runs that
  succeed (for example, 438 episodes from 10 recordings).
- **The policy (ACT):** the neural network that learns to imitate the demonstrations. It sees two 128 px camera
  images and the arm's state, predicts the next 50 actions at once (an **action chunk**) and executes 25 of
  them (1.25 s) before predicting again.
- **The approach:** the last stretch of movement towards the bowl, just before the fingers close.
  **Copied** follows my hand's path; **planned** starts 8 cm above my grasp point and goes straight down.
  Everything else (grasp point, lift, carry, place point) still comes from my recording.
- **Success rates** are measured on LIBERO's 50 fixed test scenes, which were never used to make training
  data, pooled over two evaluations (n = 100 per training seed) unless stated. Brackets are 95% confidence
  intervals.
- **Predictions fixed beforehand:** every test after notebook 06 had its prediction, and the result that would
  confirm or reject the hypothesis, written into the notebook before it ran. The verdicts below follow those
  thresholds.

## Step by step

### Where it started

Same policy (ACT), settings, simulator, cameras and test scenes; only the demonstrations differ.

- Teleoperated demos (49): **97%** [92-99].
- My demos, copying my whole motion (438 generated episodes from 10 recordings): **57%** [47-66].

Most failures never lift the bowl. When the policy does grasp, it places the bowl as accurately as the teleop
policy. So the question became: **why do the grasps fail?**

### All nine ideas at a glance

| | The idea | How I tested it | Verdict |
|---|---|---|---|
| H1 | The scripted teacher is not perfect, and a student rarely beats its teacher | the teacher's own success in the same scenes | Minor: explains at most about 15 of the 40 points |
| H2 | My recordings grip the rim at different places, so the policy mixes them up | train only on the 5 recordings with similar grasp points | A symptom, not the cause: 59% |
| H3 | Data generation also shifts the grasp point randomly (±1 cm) | compare that spread with the spread across my recordings | Probably minor; not tested |
| H4 | Clean scripted demos never show how to recover from a small mistake | add small disturbances plus the corrections (DART) | Not supported: 64% vs 67% |
| H5 | The policy commits to 25 actions at a time, too coarse for a precise grasp | let it predict more often | Rejected: 50%, and 12% when it predicts every step |
| H6 | Training images and test images look different | (ruled out by construction) | Same renderer, camera and resizing for both |
| H7 | The policy is under-trained | train 3x longer | Rejected: success fell, 69% → 61% → 58% |
| H8 | The teacher's plan needs millimetre precision the camera cannot give | build plans from deliberately wrong bowl positions | Rejected: still 90% with the bowl 3 cm off |
| H9 | The robot copies my approach to the bowl, and that is hard to learn | same data, approach planned straight down | **Confirmed: 66% → 98%** |

### H1. Is the teacher the limit?

A student trained by imitation rarely beats its teacher. My teacher succeeds in 85% of these scenes, while the
teleoperated demos come from a person and are presumably near 100%. But that explains at most about 15 of the
40 points: my policy keeps 57/85 = 67% of its teacher's success, the teleop policy 97%. **Minor.**

### H2. Do my recordings disagree about where to grasp?

My 10 recordings grip the rim at different points around the bowl (86-149°, so the wrist angle differs by up
to 60°), and each approaches along its own path. If the camera image does not say which recording to follow,
the policy may average them, and the average of two good grasps can be a grasp that matches neither.

The evidence pointed this way: the wrist angle at the grasp varies four times more in my data than in the
teleop data, and averaging the policy's own overlapping predictions breaks my policy (12%) but not the teleop
one (100%). Yet training only on the 5 recordings with similar grasp points gave **59%**, no better (I had
fixed beforehand that at least 70% would make this the main cause). And once the approach was planned (H9),
all 10 recordings, grasp points as varied as ever, reached 98%. **Real, but a symptom, not the cause.**

<details>
<summary>Evidence</summary>

Wrist angle at the moment of grasping, across episodes: teleop spread 5.6° (10th-90th percentile -12° to 1°),
ours 21.3° (-8° to 51°), four times wider (`results/act/demo_consistency.jsonl`). Averaging the policy's own
successive predictions (temporal ensembling) drops ours to 12%, mostly missed grasps, but leaves teleop at 100%:
its predictions agree with each other, ours switch between grasps. Missed grasps dominate the failures; 9x more
data of the same kind barely helps.

Direct test (notebook 08, prediction fixed beforehand: >= 70% would confirm H2 as the main cause, <= 60% would
reject it): ACT on the 5 demos with grasp sides within 10° reaches **59%** [49-68] (2 evals), the same as
`ours_all`. Missed grasps halve (7.5 vs 16 per 50 episodes) and averaging hurts less (32% vs 12%), but
placement errors rise (9 vs 1 on the plate > 3 cm off), so the total does not move. Notebook 13 settles it:
with the approach planned, all 10 demos (inconsistent grasp sides) reach 98% [93-99].

Results: `results/act/ours_consistent_s0/`, `results/act/ours_all_vertical_s0/`.
</details>

### H3. Does the random shift of the grasp point add confusion?

To make many robot demos from a few recordings, data generation moves the grasp point by about ±1 cm along the
rim. That adds variety exactly where the gripper closes. But only successful runs are kept, and the added spread
(about 11° around the rim) is small next to the spread across my recordings (about 20°): together about 23°.
**Probably minor; not tested** (the test would be to regenerate with `--grasp-sigma 0` and retrain).

### H4. Do my demos lack examples of recovering from mistakes?

Scripted runs follow their plan almost perfectly, so the data never shows how to correct a small error. A
human teleoperator corrects all the time, which shows the policy how to recover. Once my policy is a few
millimetres off, it may be somewhere it has never seen.

I regenerated the same 5 recordings on the same scenes, once clean and once with DART (the executed motion
disturbed by a median 8 mm, with the teacher's corrections as the labels). Clean **67%**, with corrections
**64%**. I had fixed beforehand that a gain of at least 15 points would confirm the idea. **Not supported.**

<details>
<summary>Evidence</summary>

Notebook 09 regenerated the 5 consistent demos on the same 650 scenes with and without DART noise (executed
motion disturbed by a median 8 mm, labels = the teacher's corrections). With 450 episodes each: clean 67%
[57-75], DART 64% [54-73] (prediction fixed beforehand: >= +15 points would confirm, <= +5 rejects).

Caveat: with action chunks, a frame's 50 future labels include corrections of noise that has not happened yet,
which the policy cannot predict; the DART run's training loss ended twice as high (0.24 vs 0.12), so this test
is weaker than it looks (see H7). Re-tested with longer training (notebook 10).
</details>

### H5. Does the policy commit too long to one prediction?

The policy predicts 50 actions and executes 25 of them (1.25 s) before looking again, so a small error in where
it plans to grasp is not corrected before the fingers close. My policy also needs about twice as many steps
to succeed (median 136 vs 74), so it makes more of these predictions.

Executing 10 actions instead of 25 gave **50%** (vs 57%); predicting every step and averaging gave **12%**.
Committing to one prediction is what keeps my policy on one grasp; looking more often only gives it more
chances to switch. **Rejected.**

### H6. Do training and test images differ?

**Ruled out by construction:** the generated data and the evaluation use the same renderer, camera and
resizing.

### H7. Is the policy simply under-trained?

Every run trains for 20k steps. That is about 140 passes over the 49 teleop demos but only about 12 over my
450 episodes. So I trained the same data three times longer. The training loss kept falling, but success did
not rise; it fell: **69% → 61% → 58%**. Fitting my demonstrations more closely made the policy worse when it
had to act on its own. **Rejected.**

<details>
<summary>Evidence</summary>

Notebook 10 trained the clean 450-episode set 3x longer. The training loss kept falling (L1 0.12 -> 0.07), but
success did not rise; it fell: 20k steps 69% [59-77], 40k 61% [51-70], 60k 58% [48-67] (two evaluations each;
the 20k checkpoint reproduces notebook 09's 67%). Prediction fixed beforehand: 60k >= 20k + 10 points
confirms, within 5 points rejects. Results: `results/act/ours_consistent_clean_long_s0/`.
</details>

### H8. Does the teacher's plan need precision the camera cannot give?

The teacher plans from the simulator's exact object positions. If its plan only works with millimetre
accuracy, a policy that sees small 128 px images cannot copy it. I rebuilt the same plans from deliberately
wrong object positions: they still succeed **94%** of the time with the bowl 2 cm off and **90%** at 3 cm; a
wrong plate position is tolerated up to 1.5 cm (92%), 70% at 2 cm. The plan is not fragile. **Rejected.**
(`results/act/teacher_tolerance_consistent5.json`, `tools/teacher_tolerance.py`)

### H9. Is the copied approach the problem?

**Why I looked at where the gripper closes.** After H2, H4 and H7, success rates kept telling me *that* the
policy failed, not *how*. Since most failures were missed grasps, the useful question was where each grasp went
wrong. So for every test episode I recorded the point where the gripper first closed: its sideways distance
from the bowl's centre line, and its height. The rim is 5.6 cm from the centre, so the fingers need to close
around there to pinch the rim wall.

**What it showed** (notebook 11). The teacher closes at 5.1 cm, and the teleop policy at 4.6 cm. My policy
closed at 5.5 cm in its successes but at **7.1 cm in its failures**, outside the rim, and then closed again 3-7
times without lifting the bowl. The height was right in both (about 2 cm below the rim). So my policy kept
trying, but put the grasp in the wrong place sideways.

**What that pointed to.** The grasp point in my data was fine: the teacher closes inside the rim. So the error
had to come from how the policy gets there, and that part of my data was copied from my hand. My recorded
approach follows the last 15 cm of my hand's path: it comes in sideways, skimming just above the rim, and
reaches the grasp at a different moment in every recording. The teleop policy comes down onto the rim and
closes at almost the same moment every time. A sideways path just above the rim, timed differently in every
demo, leaves a policy unsure when and where to close.

**The test** (notebook 12). Same 5 recordings, same 650 scenes and perturbations, same dataset size and
training; only the approach changed. I had fixed beforehand that at least 83% would confirm the idea.

| Approach | Policy success | Where it closes (from the bowl's centre) |
|---|---|---|
| copied from my hand | 67% [57-75] (69% in a repeat) | 5.5 cm in successes, 7.1 cm in failures |
| **planned: from 8 cm above my grasp point, straight down** | **99%** [95-100] | 4.3-4.4 cm, inside the rim |
| fully scripted (keeps only my grasp side and place point) | 100% [96-100] | |

With the planned approach, missed grasps disappear: in none of 100 episodes does the policy fail to lift the
bowl. **Confirmed.**

**Does it hold up?**

- **All 10 recordings** (notebook 13): with the approach planned, all 10, including those that grip the rim in
  very different places, reach **98%** [93-99], against 57% when copied. I had fixed beforehand that at least
  90% would mean the varied grasp points cost nothing.
- **A second training seed** (notebook 14): 96% vs 66%. Pooled over both seeds: **98% vs 66%**, 200 episodes
  each.
- **Is it the path's shape or its timing?** (notebook 15): walking my exact path at a fixed pace gives **82%**,
  halfway between copied (66%) and planned (98%). Both matter, roughly half each (the fixed pace also moved the
  grasp 0.7 cm further inside the rim, so timing and grasp margin are not fully separated).

<details>
<summary>Evidence</summary>

The object-relative teacher reaches the rim along the last 15 cm of my hand's path, bent to end at the grasp
and skimming just above the rim; when it closes differs between demos (median 54-72 steps; spread 24 steps
over all episodes). The teleop policy comes down onto the rim and closes at an almost fixed moment (spread 2.5
steps).

Notebook 11: where the gripper first closes, as distance from the bowl's axis (rim at 5.6 cm): teacher 5.1 cm;
official policy 4.6 cm (10th-90th percentile 3.3-5.3) in successes; our consistent policy 5.5 cm in successes
but 7.1 cm (5.5-10.9) in failures, after which it closes again 3-7 times without lifting. Grasp height is right
in both (about 2 cm below the rim). So our policy re-tries but misplaces the grasp horizontally
(`results/behaviour/`). The same plans with a straight-down approach: teacher 99%, closes at 4.4 cm, spread 1.2
steps (`results/behaviour/teacher_variants.json`).

Notebook 12: approach planned straight down, everything else from my demo: 99% [95-100] (98% and 100% in two
evaluations); prediction fixed beforehand: >= 83% confirms, <= 72% rejects. Fully scripted motion: 100%
[96-100]. The policy now closes 4.3-4.4 cm from the bowl's axis, like the teacher, and missed grasps disappear
(0 of 100 episodes never lift the bowl). Results: `results/act/ours_consistent_vertical_s0/`, `..._intent_s0/`.
</details>

![path shape and timing of the copied, fixed-pace and planned approaches](../assets/approach_shape_vs_execution.png)

*What "copied", "fixed pace" and "planned" mean, shown with the scripted teacher (physics only, no learned
policy). Top: the path the gripper takes to the bowl in one recording and one scene, seen from the side. My
copied approach comes in sideways about 1 cm above the rim, then goes down; the planned one comes straight down
onto the rim. Bottom: when the gripper reaches its grasp point (5 recordings x 3 scenes). My copied approach
arrives at a different moment each time (and once gets stuck); the planned approach arrives at the same moment
every time.*

## How the policy executes its predictions (notebook 06)

The first clue came before any hypothesis test. Changing only how the trained policy uses its predictions (same
checkpoints) hurt my policy badly but left the teleop policy unaffected (`results/act/*/eval_n10.json`,
`eval_te.json`):

| How predictions are executed | teleop | my demos, all 10 | my demos, 5 consistent |
|---|---|---|---|
| execute 25 of 50 predicted actions, then predict again (default) | 97% (n=100) | 57% (n=100) | 59% (n=100) |
| execute 10 of 50, then predict again | 96% | 50% | - |
| predict every step and average all predictions for that step (temporal ensembling) | 100% | **12%** (33 of 44 failures never lift the bowl) | 32% |

Looking more often does not help my policy, and averaging its predictions destroys it: its predictions disagree
with each other. With the approach planned (`ours_consistent_vertical`), averaging is harmless again (92%;
default 99%). See H2, H5 and H9.

## Order of the experiments

| Notebook | Question | Prediction fixed beforehand | Outcome |
|---|---|---|---|
| 06 | Does executing fewer actions per prediction, or averaging predictions, change success? Do my demos grasp consistently? | (diagnostic) | Mine: 50% with 10-step chunks, 12% averaged; teleop unaffected. Wrist-angle spread at the grasp 21° vs 5.6° |
| 08 | H2: do 5 recordings with similar grasp points close the gap? | >= 70% confirms, <= 60% rejects | 59%: rejected as the main cause |
| 09 | H4: do examples of recovering (DART) help? Does more data help? | DART >= clean + 15 confirms, <= +5 rejects | Clean 67%, DART 64%: not supported |
| 10 | H7: are the policies under-trained? | 60k >= 20k + 10 confirms, within 5 rejects | 69 → 61 → 58%: rejected |
| 11 | Where and how do the policies fail? | (diagnostic) | Failed grasps close 7-8 cm from the bowl's centre (rim at 5.6 cm) and retry 3-7 times |
| (local) | H8: does the teacher need millimetre precision? | (physics only) | 90% with the bowl 3 cm off: rejected |
| 12 | H9: does planning the approach close the gap? | >= 83% confirms, <= 72% rejects | 99%: confirmed; fully scripted 100% |
| 13 | Do all 10 recordings (varied grasp points) also reach that level? | >= 90%: no extra cost | 98% |
| 14 | Does 67 → 99 survive a second training seed? | planned >= 90%, copied <= 75% | 96% vs 66% |
| 15 | Is it the path's shape or how it is executed? | >= 90%: execution; <= 75%: shape | 82%: both contribute |

## Looking back

With the answer in hand, the earlier findings read differently. The collapse under averaging (H2's main
evidence) belonged to the approach: with the planned approach, averaging costs 7 points, against 27-45 before.
Consistent grasp points (H2) and more data probably helped a little because they made the approach less varied;
DART (H4) and longer training (H7) plausibly could not help because they did not change what the policy had to
imitate. These are readings after the fact, not tests.
