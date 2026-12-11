# HANDOFF: the ellipse and the two sticks (2026-12-07)

**Current work (walk and point) is in `handoff_walk_point.md`: read that first.** This file is the history.

## STATUS, 2026-12-08 12:30: blue APPROVED by José (`walk_far_v17`), stage walk_point (walk and point) started

- José: "por ahora esta etapa está muy bien"; smoothing touches later. Next policy = **walk and point**, from v17; then **pick** (fingers, left/right magnitude = hand opening). Not "walk and pick" yet.
- Spec: left target = left hand, right target = right hand; many random points in the green zone, the hands get ever closer. Choreography: far point (walk), then one nearer, then the hands; a SMOOTH domain:
  outside = the legs, nearer = hands and feet together, very near = fingers (next stage). Points in a slice of the green CYLINDER, 0-20 cm above the floor now, desk height in a later specialised round
  (he fears a flat policy that cannot go up later: keep z varied). Smoothness, and with no order be STILL, "no pegando saltos".
- Fingertip touch IS an input (10 sensors, x 5 frames; checked live: the sensors fire on the floor). No stage has rewarded using it yet.
- Stage `walk_point` (`_walk_point_cfg`, `HandTargetCommand._resample_point`, `give_place`, `hand_share`, `aim_w`), gate `legged_gym/scripts/walk_point_eval.py`, tests `tests/test_walk_point.py`.
  v17 on the gate: 8.86, hands 73 cm away, a foot in the air 25 % of the time with no order.
- RL alone from v17 (200 it): hands 73 -> 66 cm and the run lost (1.0 -> 0.4 m/s). So a TEACHER (`mjlab_tasks/antagonist/point_teacher.py`): v17 far, `g1edu_hands_v6_8` near (it crouches to 0.40 m), arms by a table IK.
  Teacher 5.1-6.0: hands 27-39 cm, run kept, 2-6 % falls. DAgger into v17's weights (`legged_gym/scripts/point_distill.py`) -> `policies/g1edu_antagonist_walk_point_v0` (log `logs/walk_point/distill0.log`). THEN RL from it (walk_chain.py --stage walk_point).
- Viewer (code in `-hands`, needs a RESTART of 9017 to load): green points are sent to walk_point policies, fixed in the world; `set_hand_point` and clicks on the map (left = both, Shift = left hand, right click = right hand), hand-to-point cm shown.
- The old Kaggle `walk-far` version 5 is still queued since 06:07; its stage is approved, it is only polish.

## STATUS, 2026-12-07 18:00: figure FIXED, stage walk_far (blue band) training

- José's plan: the zones split the input domain, one specialised policy per zone, combined later. Blue = "far" (lejano): not within the hands' reach, legs and body go there.
  Green = the hands work, the legs only serve them ("como una grúa de partes"), from far to near; first step there: point the hand at x, y, z (z = floor, so it should crouch). One after another: **blue now, green next**.
- Figure: no selector, three constants in `reach_zones.py` (TORSO, REACH, FAR = 0.27, 0.61, 0.95 m ahead; sideways x1.355). He may correct them. Blue edge +25 % (he said 20-30 %). `set_reach_figure` is gone.
- Stage `walk_far` (`_walk_far_cfg`, `HandTargetCommand.give_far`): the SAME random point of the blue band in both hands; the robot ends up FACING it (the map's arrow points at it) and goes there.
  Speed 1.5 m/s asked on the outer edge down to 0.2 at the inner border, 0 once within reach. 70 % held (keeps its direction in the world), 30 % fixed spots. This replaces "coincide = displace without turning" for twin points.
- Viewer: policies with `"stage": "walk_far"` in meta.json get one point PER STICK, sent and drawn as they are (`MjlabWalkTargetAdapter._pin_far`; José: never merge the sticks, coinciding is a particular case). The direction counts from the heading when that stick is pushed. walk_far_v1 handles them untrained, 0 falls: L ahead + R right turns 41 deg right at 0.48 m/s, one hand only turns there at 0.3 m/s.
- Gate `legged_gym/scripts/walk_far_eval.py` (lower is better): walk_two_trial 5.89, walk_v0 8.00, walk_v1 8.17 (`logs/walk_far_bases.json`). Tests: `tests/test_walk_far.py`, `-hands/tests/test_two_sticks.py`.
- Running: local chain, 20 min blocks from walk_two_trial (`logs/walk_far_chain.log`, `policies/g1edu_antagonist_walk_far_chain/`; stop with a STOP file there), accepted blocks become `g1edu_antagonist_walk_far_v<k>`.
  Kaggle `jostabuyo/rugiar-antagonist-walk-far` (private, 120 min, from walk_v0), queued 17:59. Builder: `kaggle/antagonist_walk/build.py --stage walk_far`. Gate every model_*.pt.
- 18:25: block 1 ACCEPTED = `walk_far_v1` (5.97 -> 4.27), active on 9017: faces the point within 2-4 deg from all 8 directions, 0 falls, hands 3 cm. Weak: ~0.5 m/s at any distance (1.5 asked at the edge),
  does not stop (fixed spots, released: 0.2 m/s). From block 2: walk_stand_still fixed (it went off 10 cm away from the spot) and -6, rel_stand 0.2, walk_track std back to 0.25. The queued Kaggle run has the OLD values.
- 18:50: block 2 REJECTED (4.71 vs 4.28): the stronger stand_still did not teach it to stop. Merges of walk_far_v1 with stand_v5 (`logs/walk_far_merge/`, k 12): 50/50 stops like stand_v5 (drift 1.12 -> 0.23 m),
  still faces the points, slower (0.51 -> 0.37 m/s), same score (4.68 vs 4.69). It is the chain's head from block 3 on. Also new: a walk_far point within reach is sent as zeros (= no order), reward `rest_symmetry`,
  gate terms `rest_v` (stand_v5 itself reads 0.10: sway and pushes) and `rest_asym_rad` (scores before this are ~0.3 lower). Asymmetry at rest: walk_far_v1 0.23 rad, stand_v5 0.39.
- Local chain relaunched 19:07 with José's go (block 3, head = that merge, rest_symmetry 1.5).
- 19:34: block 3 ACCEPTED = `walk_far_v2` (4.90 -> 4.36; walk_far_v1 reads 4.69 at k 12 on this gate), in the viewer's list. Facing 2-3 deg, hands 2 cm, released drift 0.64 m (v1 1.12, the merge 0.34), but 0.38 m/s (v1 0.51),
  slip/m 0.58 (v1 0.33), and asymmetry at rest NOT better: 0.33 rad (v1 0.23). Block 4 goes on from it.
- 20:18: block 4 rejected (tie), block 5 ACCEPTED = `walk_far_v3` (4.35 -> 4.18; 0.40 m/s, drift 0.55 m, slip 0.49, asymmetry still 0.33: fixed wrist offsets). From block 6: walk_progress 8, rest_symmetry 4, wrist_symmetry 1.5.
  Kaggle `walk-two` RUNNING since about 20:00, `walk-far` queued.
- 21:08: blocks 6 and 7 ACCEPTED = `walk_far_v4`, `walk_far_v5` (4.16 -> 3.37): 0.72 m/s at the edge, drift 0.35 m, slip 0.30, asymmetry 0.20 rad, facing 2-3 deg, 0 falls. Weak: 0.59 m/s near the inner border with 0.33 asked.
  walk_progress now takes overspeed away (block 9 on). Both Kaggle runs RUNNING at 21:09 (they have the old weights).
- 21:52: `walk_far_v6` (3.20: fastest, 0.85 m/s, but 0.70 near the inner border) and `walk_far_v7` (3.05, first with the overspeed term: 0.70 / 0.64 / 0.53 m/s at edge / middle / inner, drift 0.25 m, asymmetry 0.13). Block 10 goes on from v7.
- 22:10: Kaggle `walk-two` DONE (1190 it, `logs/kaggle_walk_two/`). Gated every 100 it. Own gate (--level 1.245): 4.10 (trial) -> 3.13 (model_1100). On the walk_far gate 4.9-5.7 against 3.0 of `walk_far_v7` (it translates, does not face).
  Merges v7 + model_900/1100 at 15/30/50 %: all worse than v7 (3.16-4.00). Discarded for the blue band; keep model_1100 as a possible base for two different points.
  It ran on ONE GPU: the 2-GPU run died after the critic warm-up (broadcast_parameters on inference tensors). Fixed in `mjlab_train.py`; the running Kaggle `walk-far` still has the bug, so expect one GPU there too.
- 22:36: block 10 rejected, block 11 ACCEPTED = `walk_far_v8` by a hair (noise level): the local blocks are levelling off. Block 12 running.
- 22:40: Kaggle `walk-far` version 1 DONE (old weights, one GPU, 1210 it, `logs/kaggle_walk_far/`): best 3.62 (model_1118) against 2.97 of v7. Merges with v7 at 15/30/50 % all worse (3.34-3.91, `logs/walk_far_merge/kaggle_far.json`).
  v6 + v7 50/50 ties v7 (3.07 vs 3.05) and is a bit faster (0.78 vs 0.71 m/s).
- 22:45: Kaggle `walk-far` VERSION 2 RUNNING, 120 min, from `walk_far_v8`, today's rewards and the 2-GPU fix. Base in the private dataset `jostabuyo/rugiar-antagonist-base` (`build.py --dataset`). Output to `logs/kaggle_walk_far2/`.
- 2026-12-08 01:15: Kaggle version 2 DONE on both GPUs (the fix works; 1290 it, `logs/kaggle_walk_far2/`): best of 10 gated = model_1145, 2.71 against 2.81 of the local `walk_far_v13` (k 24; v9-v13 = blocks 12-17).
  Averages of the two tie (2.74-2.75). ADDING both gains to their common ancestor wins: v8 + s (v13 - v8) + s (model_1145 - v8). s 0.75 = `walk_far_v14`: 2.64, 1.01 m/s at the edge; s 1 = `walk_far_fast`: 2.64, 1.17 m/s,
  but faces worse (10-16 deg at the edge) and peak torque 0.75. Each had 1 fall in 360 episodes (v13 and model_1145: 0). Scores in `gate_mix.json`.
  METHOD: start the local chain and Kaggle from the SAME base, then add the gains. Both now start from v14: local from block 19, Kaggle version 3 (120 min, pushed 01:17, output to `logs/kaggle_walk_far3/`).
  Still weak: fixed spot behind (reached without finishing the turn, 112 deg off), 1.5 m/s asked.
- 03:45: Kaggle version 3 DONE (1240 it, `logs/kaggle_walk_far3/`): model_1145 2.41, local `walk_far_v16` 2.50, v14 2.55 (k 24). v14 + 0.75 of both gains = `walk_far_v17`: 2.33, 0 falls in 360, 1.01 m/s at the edge,
  slip/m 0.22 -> 0.16, facing 14 -> 9 deg, spot behind 113 -> 62 deg off; drift with no order 0.31 -> 0.37 m, peak torque 0.68 -> 0.73. Speed did NOT grow this round.
  Both lines restarted from v17 (local block 25 again, Kaggle version 4, output to `logs/kaggle_walk_far4/`).
- 2026-12-08 06:10: PLATEAU. Kaggle version 4 from v17 (`logs/kaggle_walk_far4/`): 2.36 at best (model_1100) against 2.31-2.37 of v17, 1.0 m/s; local blocks 25-30 all rejected. `walk_far_v17` is still the best.
  Rewards changed: `walk_track` rel_std 0.4 (std 0.25 paid 2 % at 1.0 m/s with 1.5 asked) and `rel_edge` 0.35 (points right on the outer edge). Both lines restarted from v17 with that:
  local block 31 (30 min blocks, critic warm-up), Kaggle version 5 (output to `logs/kaggle_walk_far5/`). Then add the gains (base v17) as before.
- 10:50: local chain STOPPED (STOP file in its folder; delete it to go on) so that José validates `walk_far_v17` in the web. Blocks 31-37 with the new rewards rejected (best speed 1.10 m/s, b35, facing worse, 1 fall);
  v17 + 1-3 x their mean gain is worse too (`logs/walk_far_v17_sum/`). Block 38: see `logs/walk_far_chain.log`. Kaggle version 5 still QUEUED since 06:07. Wait for his verdict before the next recipe.
- NEXT (José): when Kaggle ends, gate its checkpoints, then MERGE the best one with the local head (weight average, several ratios, as `walk_trial.py` does; both descend from walk_v0), gate the merges,
  and fine-tune the winner so that it RESTS IN A SYMMETRIC POSTURE (no order = stopped, left and right mirrored). Reward and metric exist (see above).
- A queued Kaggle run cannot be updated in place: a push is a new session, at most 2 GPU sessions at once (rejected 18:23).
- The older Kaggle `walk-two` is still queued (José: "esperamos este procesamiento"). It trained for the OLD edge: gate it with `walk_two_eval.py --level 1.245`, and with walk_far_eval too.

## STATUS, 2026-12-07 later: figure accepted "bien por ahora", walk_two training on Kaggle

- José's spec for the two targets: they COINCIDE = displacement without turning; they DIFFER IN ANGLE = the robot turns that angle. Also: reward both hands at the same height.
  Rule and its tests: `reach_zones.turn_order`, `tests/test_walk_two_turn.py`. Ours, told to José, not confirmed: after the turn it walks where the points coincide;
  no walking with 90 deg or more to go; a symmetric pair (L left + R right) does not turn; half turns are capped at 170 deg.
- Stage `walk_two` (`_walk_two_cfg`), base walk_v0 (takes the near points better than walk_v1), std capped at 0.12, entropy 0, lr 1e-4, critic warm-up 30.
  New rewards: `walk_progress` (walk_track is flat far from the asked speed), `walk_turn`, `hands_level`. Gate: `legged_gym/scripts/walk_two_eval.py`.
- Local 14 min trial (230 it, `logs/walk_two/t2_*`): score 4.91 -> 4.21, hands 17 -> 6 cm, yaw error 37 -> 21 deg, 0 falls; turns barely started (miss 0.79 -> 0.76), ahead slower (0.45 -> 0.31 m/s).
- Kaggle `jostabuyo/rugiar-antagonist-walk-two` (private, 120 min, T4x2), built by `kaggle/antagonist_walk/build.py`: embeds the unpublished files, no push to the public repo.
  Output goes to `logs/kaggle_walk_two/`. Gate EVERY model_*.pt (k 16) and keep the best, also against walk_v1 `--bridge`.
- Viewer DONE: a policy whose meta.json says `"stage": "walk_two"` gets the two real points and turns (`MjlabWalkTargetAdapter.set_policy_stage`, `Policy.stage`); the others keep the bridge.
  The map shows "Left to turn". Loaded and active on 9017: `g1edu_antagonist_walk_two_trial` (the 14 min trial, NOT a release; delete it once the Kaggle winner is in). Install the winner with that stage in its meta.json.

## STATUS, 2026-12-07 evening (older): steps 1-4 of section 5 DONE, waiting for José to PICK THE FIGURE

Viewer running on 9017/9021, flat floor, walk_v1 active (log `logs/driver_two_sticks.log`). Nothing training, locally or on Kaggle. Nothing committed.

- **Reach measured** (`legged_gym/scripts/hand_reach.py`, results `logs/hand_reach.json`): 40 000 collision-free random poses per set, kinematic only.
  Behind = ahead (p99 0.47 m both, arms only); sideways 0.61 m. With the waist: 0.59 ahead, 0.58 behind, 0.68 sideways. So the symmetric figure is right.
- **Figures** (`mjlab_tasks/antagonist/reach_zones.py`, the one helper): reach limit = mean + k sd, outer edge = 1 sd further, inner = mean - 1.5 sd. Semi-axes ahead x sideways, cm:

| | torso (red) | reach (green) | outer edge (amber) |
|---|---|---|---|
| small: arms, +1 sd, 85 % | 16 x 25 | 37 x 60 | 46 x 73 |
| medium: arms + waist, +1.5 sd, 94 % | 15 x 20 | 49 x 67 | 61 x 83 |
| large: + leaning, +2 sd, 98 % | 15 x 20 | 59 x 75 | 71 x 91 |
| **jose (default)**: his changes on medium: centre +20 %, green up to medium's outer edge, ring 30 % wider; then centre bigger again (x1.5, amount ours) | 27 x 37 | 61 x 83 | 76 x 103 |

He asked for these sizes and colours (ring blue, centre red, green) after seeing medium; he said it gets "más cerca" of what he imagines, NOT yet a final yes. Left hand point is now magenta (blue would vanish on the ring).

- **Two sticks**: `ControlService.set_sticks(left, right)` and `set_reach_figure(name)`; WASD = left hand (magenta), arrows = right hand (orange), only on this family
  (`stick` field in `web/keymap.json`). Map of both points and figure selector in the Command panel. Tests: `-hands/tests/test_two_sticks.py`.
- **The bridge** (`MjlabWalkTargetAdapter.BRIDGE_M = 1.0`): today's policies do not understand the new command, measured with `legged_gym/scripts/two_stick_probe.py`
  (walk_v1, raw points): at the figure's edge it crawls ahead (0.06-0.13 m/s; 0.19 at 1 m, 0.39 at 2.5 m) and with one hand only it does not walk. No falls in any case.
  So the viewer draws the two real points but sends both blocks the same point, 1 m away in the mean direction. Set it to None for policies trained on two points.
  Points within reach are drawn but not sent (no policy moves a hand to a target yet).
- **Next training must**: sample inside the outer edge, one hand only and different points included, and walk at full speed at 0.5-0.9 m. Not started: it waits for the figure.

Below: the original handoff.

Next session starts HERE. Background (method, gates, lessons): top section of `docs/handoff_antagonist.md`.
Everything is in the worktree `/Users/josetabuyo/Development/GIAR/RobotUniversityGiar-antagonist`; the web runs from `../RobotUniversityGiar-hands`.

## 1. Result of the last experiment

Finished 12:51. **No walk block was accepted: the latest walk is still `g1edu_antagonist_walk_v1`**, the one José saw and liked. Best stand: `stand_v5`.
Nothing is training. The chain folder holds a `STOP` file: delete it before launching that chain again.

Walk gate, 16 episodes x 8 directions, lower score is better, all from the same base (50/50 merge of walk_v1 and walk_v0, not installed):

| | score | arrives | time | turn | slip/m | jerk/m | impact/m |
|---|---|---|---|---|---|---|---|
| base | 1.769 | 98 % | 6.6 s | 28.9 deg | 0.690 | 12.2 | 168 |
| b5 | 2.768 | 39 % | 9.8 s | 33.8 deg | 0.776 | 15.3 | 218 |
| b6 | 2.659 | 40 % | 9.8 s | 27.6 deg | 0.741 | 14.9 | 212 |
| b7 | 2.913 | 32 % | 10.2 s | 24.8 deg | 0.801 | 17.3 | 246 |

The "sweet spot" weights (foot_slip -5, joint_acc x4, soft_landing x4, walk_arrive 3) made the robot advance much less and did not improve slip,
smoothness or impact per metre. Several weights moved at once, so which one is to blame is unknown. These weights are STILL in `_walk_translate_cfg`:
do not train with them as they are. Next time move one term at a time (foot_slip first, about -2), starting from b1-b3's weights
(foot_slip -1, joint_acc x1, soft_landing x1, walk_arrive 1 std 0.3, no_turn -3, heading_hold 3), which cut the turn to 15-19 deg with 61-85 % arrivals.

## 2. What José asked for (2026-12-07, dictated, condensed from his Spanish)

José saw walk_v1 on the still floor: "funciona de maravillas", "ya tenemos resuelta la marcha". Next:

1. **Ellipse instead of the square.** The pointer is now projected on a square around the robot. He wants an ellipse, "el robot tiene un pie
   en cada foco", or "ancho de hombros": two points referenced to the body, the robot in the middle. It represents "un radio donde las manos no pueden llegar a tocar".
2. **The ellipse is the working reference** for training, reach and the two sticks, not only a drawing.
3. **Two sticks, two points.** Each stick aims one hand's target. Both points visible on screen.
4. **Keyboard to try it:** WASD = one stick, arrow keys = the other. He did not say which hand is which; proposed: WASD = left, arrows = right (as they sit on the keyboard).
5. **New generations of policies** are trained and monitored with two sticks, with tasks that need a DIFFERENT position for each target.

Long-term goal: the two sticks point the two hands, and "las manos tienen a todo el cuerpo a su servicio". Gradual.

Decided earlier the same day: turning (walk_gyre) comes from the ANGLE difference between the two targets (right ahead + left to the left = turn left).
Magnitude is reserved for opening/closing the hand and other uses. x, y, z are always a real position; z has 0-20 cm of noise in the walk stage.

### Refinement, same day: the figure is the REACH of the hands (this wins over "a foot in each focus")

José: he wants "una figura aproximada para el alcance de manos, como si fuera la media y unos desvíos más, como criterio estadístico",
the shape the robot's whole reach covers, and it must tell apart FAR from VERY FAR (the vector distance differs although both are out of reach).

| Where the target is | What the robot does |
|---|---|
| Outside the figure (far, very far) | moves its feet, trotting, until it gets there; how far matters |
| Inside the figure (within reach) | each target IS the position of that hand |

Where it leads: the policy that walks up to something and grabs it. In stages, not now.

**Agreement that gates the training: we generate the figure, José picks it looking at his local web, and only then the next trainings are launched.**

My proposal for building it (José has not seen it):
- Sample many poses within the joint limits (arms; then arms + waist; then also crouching), discard self-collisions, and record each palm's position in the pelvis heading frame.
- Per hand: mean and covariance of those points, drawn as 1, 2 and 3 sigma ellipses on the floor; plus the real envelope to compare. The two hands' ellipses side by side, or one that covers both.
- Uniform joint sampling is a choice, not "the" distribution: the sigmas depend on it. Report what share of reachable points each contour holds.
- Reach has height too (targets are x, y, z): compute it in 3D, show the floor projection first.
- Outside, use the distance to the figure's edge, not only in/out, so far and very far stay different.
- Show 2-3 candidate sizes of the banded ellipse (next subsection) that José can switch between in the viewer.

### FINAL FIGURE, José's last word (this wins over everything above)

One ellipse around the robot, split into concentric bands ("coronas"), softly shaded, each in its own colour. From outside in:

| Band | Meaning | Target there |
|---|---|---|
| Beyond the outer edge | does not exist: not in the training samples, not drawn, the joystick cannot get there | never |
| 1. Outer band | OUT of reach (far) | the robot walks/trots there |
| 2. Middle band | WITHIN reach | each target is that hand's position |
| 3. Inner zone | OUT of reach again: the robot's own torso keeps the hands out | not a valid hand position |

- Symmetric left-right, and front-back too. He is not sure the robot reaches behind as it does ahead and asked himself whether an asymmetric figure is worth it;
  his call for now is SYMMETRIC. Measure the reach behind and tell him the number, but draw it symmetric.
- Outer band width: "un desvío estándar o algún criterio así". So: middle/outer border = the reach limit from the statistics; outer edge = about one deviation further.
- Full stick deflection = the outer edge at most. Far and very far are positions inside the outer band.
- Consequence to raise with him: the walk stage trains with points at 2-3 m, which this figure leaves out. The new stages should sample inside the outer edge.

## 3. Geometry, measured on the model in its reset pose (pelvis heading frame, x ahead, y left)

| Point | Position |
|---|---|
| Feet | y = +-0.119 m, x = 0.014 |
| Shoulders (roll link) | y = +-0.141 m, 0.289 m above the pelvis |
| Arm, shoulder to palm centre | 0.185 + 0.184 + 0.119 = 0.49 m stretched (without fingers) |

With foci at +-c and semi-axis b ahead, the side semi-axis is a = sqrt(b^2 + c^2). Out of arm's reach means about b > 0.5 m ahead and a > 0.63 m to the side
(arms only, no leaning; not simulated). This is the first idea (feet as foci), superseded by the refinement above. **Consequence:** with the feet as foci and b = 0.65, a = 0.66: to the eye, a circle. To LOOK like an ellipse it needs
foci further apart, or semi-axes chosen directly. Show José the real one first and let him judge; keep c and b as config values.

## 4. Where the code is

| Piece | Place | Today |
|---|---|---|
| Drawing (square, point, ring, arrows) | `mjlab_tasks/antagonist/target_command.py`, `_walk_vis` | one point (mean of both targets), grey square of +-`walk_square` |
| Point sampling in training | same file, `_resample_command`, `walk_axis` branch | same point in both blocks, on `walk_ring` (2-3 m) or the square |
| Command from outside | same file, `set_walk` (both equal), `set_target` (one hand) | `set_target` already takes one hand |
| Velocity and distance used by rewards | same file, `walk_vector` / `walk_velocity` | use the MEAN of the two targets |
| Stick to point | `-hands/legged_gym/control/mjlab_adapter.py`, `MjlabWalkTargetAdapter._pin_command` | one stick, point at `walk_square` m, deflection = magnitude |
| Control surface | `-hands/legged_gym/control/service.py` `set_walk_target`; allowed methods in `transport.py` | one point |
| Keyboard | `-hands/web/keymap.json`, `-hands/web/app.js` (key handling ~2280-2700) | WASD = vx/vy; arrows up/down = height, left/right = yaw |
| Stages | `mjlab_tasks/antagonist/g1_edu_antagonist_env_cfg.py`, `STAGES` | stand, stand_tiles, walk |
| Gate / trial / chain | `legged_gym/scripts/walk_eval.py`, `walk_trial.py`, `walk_chain.py` | |

`mjlab_tasks/antagonist` and the policies in `-hands` are symlinks to this worktree. `scenarios.py`, `mjlab_adapter.py` and `web/` are NOT: edit those in `-hands`.

## 5. Proposed order

1. Compute the reach and fit the candidate figures (section 2, refinement). Draw them and two points (left and right in different colours) in `_walk_vis`; parameters in `HandTargetCommandCfg`, one helper used by drawing, sampling and adapter.
2. Two-stick command through ControlService (never around it): a new method taking left and right sticks; add it to `transport.py`'s list and a test next to `tests/test_control_transport.py`.
3. Keyboard: WASD and arrows as two sticks ONLY for this family (`capabilities.walk_target`); the hands family keeps arrows = height/yaw. Plain JS, no build.
4. Restart the existing viewer on 9017/9021 (never a second server), flat floor: drop `--scenario moving_tiles`. José tries it and PICKS THE FIGURE.
5. Only after he agrees, training: targets sampled around the chosen figure with a different position per hand; new gate cases for it; trial of merges; gated chain.

Watch out:
- Today's policies always saw the SAME point in both blocks. With two different points their behaviour is untested. Equal points must keep working.
- The walk stage trains with points at 2-3 m, the stick places them at 1 m. If the ellipse becomes the reference, decide that distance on purpose.
- One stick released: that hand has no order (magnitude 0, zeros), but `walk_vector` would still average it in. Must be handled.

## 6. Questions for José (do not block steps 1-4)

- Does the angle difference set the turning speed or the final heading? Does it keep walking while it turns?
- Magnitude is still the walking speed. If it is freed for the hands, what sets the speed: how far the stick is pushed, or the distance to the point?
- Commit? Nothing from 2026-12-06/07 is committed in either worktree, stand_v5 included, and `docs/` is gitignored.
