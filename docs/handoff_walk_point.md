# HANDOFF: walk and point (stage `walk_point`), 2026-12-08 12:55

Start here. History and the blue band: `handoff_two_sticks_ellipse.md`. Family background: `handoff_antagonist.md`.

## 0. UPDATE 2026-12-09 23:45 (wins over everything below) -- NEXT SESSION, START HERE

2026-12-11 11:45 (José, meeting a teammate at 14:00): RESULTS: baby -> v4 (5.877 vs 6.090), brake -> v5
(5.870 vs v4 6.033; the same v4 scored 5.877/6.033 in two exams: ~0.15 is noise). point_volume hand mean 0.448
(v3) -> 0.404 m (v5), at z 1.0 0.79 -> 0.70 m, falls 1.6% -> 0.4%. FORGETTING exam (walk_point stage, zs 0/0.1/0.2,
`logs/point_volume/forget_walk_point.json`): point_floor 3.83 / v3 4.00 / v5 4.07; floor hand 0.202 -> 0.225 m,
within 10 cm 15% -> 9%; far run 1.22 -> 1.10 m/s (brake, expected); falls better. Mild erosion on floor points.
mix run (hand_near 0.5) STOPPED at it ~12: José 11:50 "el piso a nivel 0 fue un error... olvidémonos un rato del
piso". New `mjlab_train.py --point_z_min Z` (walk_z = (Z, top), drops point_volume's rel_low_z floor share) and
portions.py `--z_min` (exam zs then Z, mid, top; live_run now carries pid, else the card said "stopped").
-> RUNNING `portions.py --base v5 --tops 1.0 --z_min 0.3 --iterations 300 --prefix lift --extra "--hand_near 0.7
--hand_near_s 3 --brake_decel 0.8"` (log lift.log, cuts live_snapshot_lift.log). Floor specialisation: later, own task.
LIVE CUTS in the card (web): live_snapshot.py now writes snapshot/snapshot_iter/snapshot_at/snapshot_cost_s into
the live_run file, reads "monitor" (card switch -> ControlService.set_run_monitor -> ExternalRuns.set_monitor,
only that key; refused for backend != local, e.g. Kaggle), runs at nice 19 and spaces cuts so cutting stays under
--budget 0.05 of wall clock (a cut ~9 s of one core). portions.py starts it itself (--no_snapshots to skip),
passing --ladder_pid (macOS pgrep skips ancestors: the first try exited at once). Card: "👁 Watch live"
follows each new cut via request_switch (web-side, app.js followWatchedRun; stops on pressing again -> back to
the previous policy, or when another policy is picked), "⏺ Monitor on/⏸ off". The web sim itself costs ~2 cores
all the time: for a long run needing the whole Mac, close the web, not the cuts. test_external_runs.py +1 test.

13:30 (José: it runs into the green and overshoots; points look low in the web): (a) `brake_decel` (cfg,
`--brake_decel`): far orders ask at most sqrt(2 a d_left) -- before, 1.5 m/s at the blue edge and 0.2 at the
green's, only 0.34 m apart; test added (15 pass). (b) Web Random points "near the hands" checkbox
(`set_random_points(near_hands=True)`, MCP too): the baby scene, 3 s orders; web was showing point_floor on 0-0.2 m
random points, not the training -- switched it to baby_100cm_s501_it239 + near hands. Server restarted (also
loads the _ITER_RE fix). (c) `logs/tools/after_baby.sh` chains, after the baby exam, `--prefix brake` (hand_near
0.7, 3 s, brake 0.8) from v4 if installed else v3, with live snapshots (log brake.log).

BABY RUN 2026-12-10 12:49 (José: "como con un bebé, se las acercamos"): `HandTargetCommandCfg.rel_hand_near` (+
hand_near_dist (0.03, 0.30) dense near, hand_near_up 0.75, hand_near_s 3 s fixed), `_bring_to_hands`; CLI
`mjlab_train.py --hand_near 0.7 --hand_near_s 3`; portions.py `--extra`. Test in test_walk_point.py (14 pass).
Running: `portions.py --base ..._point_volume_v3 --tops 1.0 --iterations 200 --prefix baby --state
portions_baby.json --extra "--hand_near 0.7 --hand_near_s 3"` (log logs/point_volume/baby.log) + live_snapshot
--prefix baby --follow (live_snapshot_baby.log). Exam vs v3 (6.091 start / 6.000 v3 own score).
Points brought to the hands are clamped to walk_z: train them with the volume's top (1.0), never a low portion.

RESULT 2026-12-10 (transient ladder pvt2, finished 03:41, nothing running now): 0.4 m twice no gain (start 4.48/4.50,
best 4.54-4.56); installed point_volume_v1 (0.6 m, 5.051 vs 5.111), v2 (0.8 m, 5.553 vs 5.667), v3 (1.0 m, 6.000 vs
6.091). Gains 1-2 %, hands unchanged: ~19 cm at 0.1 m, 34 cm at 0.5 m, 77-80 cm at 1.0 m (high points NOT reached).
Order length alone does not move the reach. Next lever per the list below: (2) adaptive LR by KL, then (3) std.
v1-v3 had NO curves: training.py defined `_ITER_RE` twice (str, then bytes for external runs) so
parse_training_log broke; fixed (`_ITER_RE_BYTES`, -hands) and curves reattached. The live server still runs the
old module: restart it before trusting curves of new installs in the web.

José's direction tonight: train only the TRANSIENT, not the steady state. Each order (event) should last
as long as the hands take to settle for its distance, in the web AND in training; runs should last as long
as the training curves take to settle. Everything must be MARKED so the values can be tuned.

State at 23:45:
- Ladder `logs/tools/portions.py` (pid 88953) still runs the OLD scheme. pv_40cm_s501 (100 min, 0-0.4 m)
  beat nothing: exam start (point_floor) 4.553, model_581 4.614, model_833 4.578, model_1085 4.692
  (hands ~20 cm all of them). It started pv_40cm_s502 (another seed, same recipe) at 22:46 -> ends ~00:30,
  then exam. Expect the same. DECISION PENDING for José: stop the ladder and relaunch with the new scheme.
- Training curves of s501 (`logs/point_volume/pv_40cm_s501.log`): everything flat (+-5 %) after ~100
  iterations (~11 min). The remaining 90 min gave nothing (confirmed by the exam above).
- entropy_coef is ALREADY 0 in every run; action std sits at 0.08 (learned param, never moves). Web research
  summary (in the session, sources: Andrychowicz 2020, "37 PPO details", rsl_rl defaults): entropy bonus does
  not help continuous control; in a fine-tune the KL anchor may be what fixes the plateau. Order to try, ONE
  change per round: (1) short runs (~150 it) + orders as long as the settle fit; (2) adaptive LR by KL
  (desired_kl 0.002-0.005) instead of fixed 2e-5; (3) std 0.12 decaying to 0.08; gamma 0.995 if touch reward
  stays sparse.

Measurements (all on point_floor, the active policy; point_volume_v1 does not exist yet):
- Web, 60 random points 0-0.2 m (`logs/tools/reach_times.py`, `logs/point_volume/reach_point_floor.json`):
  hands settle in a median 3.1 s (p90 4.8) whatever the distance; below 14 cm high it NEVER gets within 12 cm
  (stays ~20 cm): the problem is going down, not time.
- Calibration (`legged_gym/scripts/settle_calib.py`, NEW, `logs/point_volume/settle_point_floor.json`): all
  envs same scene, each hand its own target at the same distance d (hands' segment moved as a block), ball
  sizes, no pushes. Settle (pos 3 cm / ring 1 cm / angle 10 deg bands) = 1.15 s + 2.78 s/m x d (median;
  p90 ~ +3 s). Caveat: point_floor is palm-trained and does not reach (final 24-47 cm, ring normal ~110 deg
  off): rerun on a fingertip-trained policy before using the numbers.

Web (worktree -hands, NOT committed, server restarted on 9017/9021 at 23:40 with point_floor + v17, then
`logs/tools/rf.py` to load the 41 policies; Random points 0-0.2 m left ON):
- Policies list newest first (`status.policy_created`, folder birth time); drag order off.
- External runs panel under Policies: `~/.rugiar/live_runs/<id>.json`, written by `logs/tools/live_run.py`
  (ID key=value ..., --done). The current ladder does not announce itself: update its phase by hand
  (`python3 logs/tools/live_run.py pv_40cm_s502 phase=exam`), or wire `live_run.update()` into portions.py
  when relaunching.
- Info dock: "Default (3)" button next to "Select all"; a merge (point_floor) shows its base's curves
  (`metrics_from`).
- Info dock of the ACTIVE policy: "Live -- this robot now": env 0 reward terms in 0.1 s bins
  (`MjlabAdapter._reward_tick`, `status.live_rewards`), restarting EMPTY at every new order (the two balls)
  or episode, filling left to right in seconds; previous order faint behind; vertical lines: now (accent),
  expected settle a + b x d0 (orange, `MjlabWalkTargetAdapter.SETTLE_FIT = (1.15, 2.78)`), reached 12 cm
  (green); a colored tick on top where EACH selected curve settles (10 % of its range of its last-second
  level), listed under the chart. José: "todas se establecen en un período corto, eso tiene que durar la
  iteración en la web, y la del entrenamiento también; tenemos que poder marcarlo para ajustar los valores".
- Tests: tests/test_live_rewards.py, tests/test_external_runs.py (+ transport/delete/rename): 36 pass;
  test_two_sticks.py 13 pass alone (collecting it together with test_control_transport errors, pre-existing).
- Card on the agent page: `communication.html#point-volume-tiempos` (main repo, private).

DONE 2026-12-09 23:50 (next session): ladder STOPPED (pv_40cm_s502 killed at ~60 min, its checkpoints stay).
Web (-hands, uncommitted): each random-points order lasts a + b x d0 + hold (`MjlabWalkTargetAdapter._order_fit`,
default SETTLE_FIT + ORDER_HOLD_S 0.5), then the next comes, reached (12 cm) or missed; `set_order_fit(a, b, hold)`
in adapter/service/transport/MCP (main repo rugiar_mcp) and three fields "Order length" under Random points;
`walk_target.random` carries order_s/expected_s/d0/fit. RANDOM_DWELL_S/RANDOM_TIMEOUT_S are gone. Tests: run them
with `SIMULATOR=mjlab ../RobotUniversityGiar/.venv-mjlab/bin/python -m pytest` (13 + 36 pass). Server restarted on
9017/9021 (point_floor + v17, rf.py: 41 policies), Random points 0-0.2 m ON: point_floor misses them all (~20 cm).

Training (-antagonist, uncommitted): `HandTargetCommandCfg.order_fit=(a, b, hold)` + `rel_order_fit` (0.7) in
`_resample_point` (default None = old stages unchanged; test in tests/test_walk_point.py, 13 pass);
`mjlab_train.py --order_fit A B HOLD [--rel_order_fit R]`; `portions.py` takes `--iterations --order_fit --prefix
--state` and announces each run in the web (live_run). LAUNCHED 23:57 (hold 1.0 s, José; web default too): `portions.py --base ..._walk_point_mix2
--iterations 150 --order_fit 1.15 2.78 1.0 --prefix pvt1 --state portions_transient.json`, log
`logs/point_volume/transient.log`, runs `pvt1_<top>cm_s<seed>` (tops 0.4..1.0; exam vs start; best installed as
point_volume_v<k>). Compare with pv_40cm_s501 (old scheme, 100 min): start 4.553, best 4.692 (worse).

UPDATE 2026-12-10 00:05: settle_calib on a FINGERTIP policy (pv_40cm_s501 model_1085,
`logs/point_volume/settle_pv40_s501.json`): median fit 1.34 + 2.29 s/m x d (p90 2.70 + 3.97); point_floor gave
1.15 + 2.78. Caveat: "settled" = stopped moving, NOT reached (final 20-44 cm, angle 103-124 deg) -- the
transient is real, the reach is still missing. Web default and live server now 1.34 / 2.29 / hold 1.0 (José asked
+0.5 s). RESUME works: `portions.py --resume <model_N.pt> --resume_warmup 15 --resume_log <old log>` (actor,
critic, Adam kept; on install the two logs are joined so the web draws one history, `<run>_joined.log`;
`--top_first` skips portions already done). Running now (00:03): pvt2 = pvt1 resumed after its critic warm-up
(`logs/point_volume/pvt1_warm_model_59.pt`), order_fit 1.34 2.29 1.0, 150 it per portion, log transient.log.

LIVE SNAPSHOTS (2026-12-10 00:11, José: watch the policy being made): `logs/tools/live_snapshot.py --prefix pvt2
--every 25 --keep 3 --follow` (run it with the .venv-mjlab python: it needs websockets), log
`logs/point_volume/live_snapshot.log`. Every 25 iterations the running run's latest model_N.pt becomes
`<run>_it<N>` in the web (ONNX + curves so far, meta says "SNAPSHOT, not examined"); keeps the last 3, deletes
older ones through ControlService.delete_policy; --follow switches to the new one (request_switch, safety
decides) only while the previous snapshot is the active one -- pick one snapshot in the web once and it follows.

NEXT STEPS (in order):
1. (done) stop the ladder.
2. (done) Web: make the order length = the settle time (a + b x d0 + a short hold) instead of the 12 cm / 20 s rule
   in `MjlabWalkTargetAdapter._random_tick` (RANDOM_DWELL_S / RANDOM_TIMEOUT_S), and let the fit constants be
   set from the web (a field or a method), so José can tune them watching the live ticks.
3. Training: same rule in `target_command._resample_point` behind a cfg flag (e.g. `order_fit=(a, b, hold)`;
   time_left = a + b x d_max + hold for ~70 % of orders, the long 5-7 s stay for ~30 %), default off so old
   stages stay identical. Then portions of ~150 iterations (or stop when the curves settle; the plateau
   detector in this card: slope over 30-50 it within noise) with exam; announce phases with live_run.update.
4. Rerun settle_calib.py on the first fingertip-trained policy and update SETTLE_FIT.
5. Kaggle quota back 2026-12-12. Nothing committed anywhere (-antagonist, -hands, main repo rugiar_mcp).

## 0-old. UPDATE 16:45 (superseded by the section above)
- NEXT SESSION, START HERE (2026-12-09 21:00): point_volume ladder running (`logs/point_volume/portions.log`, state
  `portions.json`); curve watcher `logs/tools/watch_curves.sh` refreshes `logs/point_volume/teeth_live.txt` every 10 min and
  appends unrecovered falls to `teeth_alerts.log`. To do: (1) read each portion's exam (portions.log) and teeth; install is
  automatic (`point_volume_v<k>`, with curves); (2) show José the best with Random points in the web (set "up to" to the
  portion's top); (3) MCP needs `/mcp` reconnect to get set_hand_point(size)/set_point_height/set_random_points/set_sticks;
  (4) nothing committed (worktrees -antagonist, -hands, and rugiar_mcp in the main repo); (5) Kaggle quota back 2026-12-12:
  a Kaggle round of point_volume then (kaggle/antagonist_walk build.py takes --stage; check it passes --point_z_max).
- 2026-12-09 20:40: point_volume episodes 10 s (José), orders 6-10 s, approach hold 0.5-2 / stay 5-7 s. Ladder relaunched 20:40.
- 2026-12-09 20:12, point_volume v3 (José): the hand reaches with its FINGERTIPS: `reach_frame="fingertips"` = centre
  and normal (Newell, oriented like the palm's +z) of the ring of the 5 `*_tip(_Link)` bodies; aim_error/point_cos use
  them. Each point is a BALL whose radius is magnitude x 6 cm (`object_radius`, sizes 0.4-1 drawn per hand), the ring
  radius must match it: `ring_fit` (weight 6, fades with distance exp(-d/0.25); nothing in the blue) and `touch_bonus`
  now needs centre < 5 cm AND ring fit. Walk speed ignores the magnitude then. Exam: `ring_m`, `ring_err_m` (not in
  the score). point_floor on it: ring 4.5 cm, ring_err 1.5 cm, aim 74 deg. Ladder relaunched 20:12. Driver: sizes in
  random points and `set_hand_point(size=)`; web/sim draw both hands' balls alike (the left as a ring), sized.
- 2026-12-09 20:02, point_volume refined (José): 40 % of each portion's points in its NEW slice (last top to this
  top, `--point_z_new`), 30 % at 0-0.2 m; fewer far points (10 % no order, 35 % in the green, 40 % coming in from
  the blue, 15 % far only); super prizes `touch_bonus` (weight 20, palm within ~8 cm, green) and `run_bonus`
  (weight 6, >= 90 % of the asked speed towards a far point, upright). Ladder relaunched 20:02. Pruned 25 GB of
  intermediate checkpoints (prune.py), 29 GB free.
- 2026-12-09 19:56: José: raise the height "de a porciones, de abajo, donde está, hacia arriba; así busca suavemente
  las soluciones". r1 (0-1 m at once) stopped after 165 it. Now `logs/tools/portions.py` (log `logs/point_volume/portions.log`):
  tops 0.4, 0.6, 0.8, 1.0 m, one 100-min run each (`mjlab_train.py --point_z_max`), exam at 0.1 / top/2 / top of three
  checkpoints and the start, best installed WITH curves as `g1edu_antagonist_point_volume_v<k>`, next portion from it;
  saw teeth of each run in `logs/point_volume/<run>_teeth.txt`. ~2-2.5 h per portion.
- 2026-12-09 evening, NEW STAGE `point_volume` (José): points anywhere in the cylinder over the ellipse, 0-1 m high
  (`POINT_VOLUME_Z`), rewards by zone as in walk_point (blue = walk there upright, green = hands to it, pelvis as low as
  the point); 30 % of the orders stay at 0-0.2 m; orders 7-11 s. `walk_point_mix2` renamed in the web to
  `g1edu_antagonist_point_floor` (its folder here is still `..._walk_point_mix2`). Exam: `walk_point_eval.py --stage
  point_volume --seconds 10 --zs 0.1 0.5 0.9` (score = mean over the heights; `hand_dz_m` = palm minus point height,
  not in the score). Chain gate args set for it. Training: ONE long run (José: do not cut it early), 240 min from
  mix2, lr 2e-5, anchor 0.0005, critic warmup 60: `logs/point_volume/r1.log`. Watch it with
  `python3 logs/tools/sawtooth.py logs/point_volume/r1.log` (saw teeth: falls that come back). Baseline of
  point_floor on the volume exam: `logs/point_volume/base_floor.json`.
  Driver/web/MCP (in -hands and the main repo's rugiar_mcp): set_point_height (L1/R1, Q/E), set_random_points
  (checkbox under the ellipse; next point once both palms are within 12 cm, or after 20 s = miss), isometric cylinder
  in the panel, gamepad sticks; the sim draws a ball at the point's height. walk_point chain stopped (plateau ~4.0).
- 2026-12-09 11:00: chain from kaggle3 accepted v7, v8, v9 (chain gates 3.99, 3.87, 3.92). Kaggle round 4 (from kaggle3, model_1197). Confirm k=256 `logs/kaggle_walk_point4/confirm.json`: kaggle3 4.00, v7 4.00, v8 4.00, k1197 4.02, sum (kaggle3 + (v7-kaggle3) + (k1197-kaggle3)) 3.92 (3.90 at k=128). Installed the sum as `walk_point_mix2` (merge, no curves; held sticks 0.70-0.72 m in the blue, 0 falls). PLATEAU: every RL version since mix1 ties at ~4.0; hands stuck at ~20 cm. Kaggle weekly GPU quota (30 h) used up; resets ~2026-12-12. Chain keeps running locally. More of the same RL is unlikely to move hand_m; next lever is a change in the task (reward/teacher), José to decide.
- 2026-12-09 07:00: Kaggle round 3 (from mix1, anchor, 1170 it) gate k=128 `logs/kaggle_walk_point3/gate.json`: mix1 4.13, local b3 4.08, model_800 3.98, model_1170 4.00, sums with b3 4.12/4.08 (no gain this time). Confirm k=256 `confirm.json`: mix1 4.14, model_800 4.04, model_1170 4.04. Installed model_1170 as `walk_point_kaggle3` (with curves); held sticks: pelvis 0.71-0.72 m in the blue, 0 falls. Chain restarted from kaggle3 (old chain in `logs/walk_point/chain_<HHMM>`); Kaggle round 4 pushed from kaggle3, 140 min. Gains are now at the noise level (~0.1): plateau.

- José tried `walk_point_v0` ("espectacular lo que corre") but it crouched with the stick pulled back. RULE: in the blue the robot goes TALL
  ("bien erguido"), always. It crouches ONLY for a low point in the green, until the hand gets there. Low points first (later: pick from the floor
  and leave it elsewhere), then higher ones with the same policies.
- Cause: the teacher crouched in the last 0.6 m, which is most of the blue. Also one stick alone was never trained (0.2 m/s, v17 too).
- New teacher: v6.8's legs with any order (pelvis 0.70 m, 1.2 m/s, one stick too), crouch only below level 1.02, arms wait for the crouch, v17 only to be still.
  Gate (new: `short_m`, 3 more far cases; scores NOT comparable with older ones): teacher 4.20, v0 7.03. `logs/tools/held.py` shows pelvis and speed with held sticks.
- José's scenario (16:50), now the main scene (`rel_approach` 0.45): the point starts far in the blue, held, then is left in the world, comes closer as the
  robot walks, enters the green, and the hands get 5-8 s with it. The rest (held, one stick, straight in the green, no order) stays so nothing is forgotten.
  Graduality (`HandTargetCommand.asked_height`): blue = tall; outer green = still walking, crouched if the point is low, tall and careful if it is high;
  hand within reach = stand still and touch. Touching the floor is NOT needed yet: as near as it gets. Higher points come after this series.
- Rewards: `height_for_point` (3) follows asked_height; `point_touch` (6) pays only with nothing left to walk, pelvis still, exp(-hand distance / 0.15 m).
- Teacher now lowers the pelvis to 0.36 m: hands 18.7 cm, falls 1.5 %, score 4.00. More waist lean (0.4-0.5 rad) gets more hands under 10 cm but falls more when turning.
- `walk_point_v1` DONE (90 min): gate 4.83 (v0 7.03, teacher 4.00), falls 2.8 %, hands 28 cm, run 1.19 m/s, pelvis 0.70 m all over the blue, one stick or two.
  Weak: the half turn with the point behind (falls 10-19 % of the times at the edge and middle), twin points 43 cm. In the web list since 18:36.
- RL chain from v1 STOPPED at 19:55: b1 and b2 rejected (8.57 and 8.98 vs ~5.0; hands 28 -> 42 cm, drift at rest 1.4-2.2 m). Seen in the logs:
  (1) the first actor update was a jump (surrogate 0.28, b1 reward 172 -> 38); (2) hand_leg_clearance + hand_leg_contact + self_collisions cost -2.4
  while the pointing rewards paid +2.2, so RL stopped pointing. Changes: those three x0.25 in `_walk_point_cfg`, start lr 1e-5, and `--anchor_coef`
  (mjlab_train.py, walk_chain.py): KL to the starting actor in the PPO loss. Trials: `logs/tools/rl_try.sh`, results in `logs/walk_point/rl/` (anchor, noanchor, gate.json).
- Trial result (12 min, k=32): v1 4.91, anchor 0.005 4.83 (a tie), NO anchor 11.19 (hands 74 cm, falls 27 %) although it had the lower penalties and lr 1e-5 too.
  So the anchor is what stops the forgetting; the other two changes were not enough. RL has not IMPROVED v1 yet. Second trial since 20:35, from the anchor
  checkpoint (trained critic, no warm-up), 25 min each: anchor 0.001 and 0.005, gate k=64 in `logs/walk_point/rl/gate2.json`.
- Second trial (k=64): v1 4.87, anchor 0.001 4.64 (hands 25.4 vs 27.8 cm, falls 1.8 vs 2.6 %), anchor 0.005 4.78. The first one is installed as `walk_point_v2`
  (with curves): a small gain, upright in the blue as v1; the half turn still falls (1-2 of 16).
- RUNNING since 21:35: chain from v2, 40 min blocks, lr 1e-5, anchor 0.001 (to each block's start), accepts only with a gain of 0.1 or more, gate k=64;
  log `logs/walk_point_chain.log`. Chain without anchor: `logs/walk_point/chain_from_v1_no_anchor/`.
- Chain b1 ACCEPTED at 22:21 as `walk_point_v3`: 4.38 vs 4.65 (v2), falls 1.1 %, hands 23 cm; half turn falls 6 of 288 (v1 10 of 144). Confirmation gate k=128: `logs/walk_point/rl/gate_v3.json`.
- CONFIRMED at k=128: v1 4.82, v2 4.83 (a tie), v3 4.47; hands 26.5 / 26.5 / 23.5 cm, falls 2.8 / 3.0 / 1.4 %.
- Chain b2 ACCEPTED at 23:06 as `walk_point_v4`: 4.30 vs 4.46 (v3) at k=64; confirmation k=128 in `logs/walk_point/rl/gate_v4.json`. The chain goes on from v4.
- v5 (23:51) and v6 (02:09) accepted by the chain. Kaggle round 2 (anchor) did NOT collapse. Gate k=128 `logs/kaggle_walk_point2/gate.json`: v4 4.29, v5 4.21,
  Kaggle model_1251 4.19, sum v3 + (v5-v3) + (k1251-v3) 4.02; confirmed in `mix/confirm.json`: 4.03 vs v5 4.18, v6 4.15. Installed as `walk_point_mix1`
  (a merge, no curves), the best so far. STOP set at 02:35: the chain ends after b7, then restart it from mix1 (or from b7 if accepted and better).
- 02:54 chain b7 rejected (4.18); chain restarted from mix1 (head 4.10), log `logs/walk_point_chain.log`, next accept = v7. Old chain in `logs/walk_point/chain_HHMM*`.
- Kaggle walk_point version 3 pushed ~03:00 from mix1, 140 min, anchor recipe: probably the last of this week's GPU quota (resets 2026-12-12).
  When done: `logs/kaggle_walk_point3/`, gate vs the chain's head, sum with base mix1, install a sum as mix2.
- Kaggle walk_point version 2 pushed 22:51 from v3, 150 min, anchor 0.001, lr 1e-5 (first multi-GPU run of the anchor). When done: download to `logs/kaggle_walk_point2/`,
  gate several models against v3 AND the chain's head, try `sum.py`, install with `install_kaggle.sh`.
- Kaggle walk_point version 1 (150 min from v1, NO anchor) gated k=64, `logs/kaggle_walk_point1/gate.json`: DISCARDED. Best model_850 6.63 vs v1 4.86 (hands 36 cm, run 0.77 m/s;
  fewer falls, 0.6 %). Its training rewards looked as good as v1's: do not judge a round by them. `kaggle_point.sh` now sends the anchor recipe by default.
- `walk_far_v18` (old Kaggle walk-far v5, model_1208): run 1.09 vs 1.02 m/s of v17 but lower, pelvis 0.59 vs 0.64 m; nearly a tie. Not a base of walk_point.
- CURVES: José wants the training curves in the web for every RL policy (distillations and merges may lack them). The chain attaches them; Kaggle rounds: install with `logs/tools/install_kaggle.sh`, never by hand.
- Web: selector "Sticks move in: Blue / Green / Both" (`set_stick_zone`), default blue. Tests pass; live check through the WebSocket.
- DISK: José said yes; `logs/tools/prune.py --go` deleted 27.7 GB of intermediate `model_*.pt` (keeps the last of each run and any one named in a json). Run it again as RL blocks pile up (0.6 GB each), after asking him.

## 0b. UPDATE 13:40

- José: use the crouch-walk of other families as a 1-to-1 tutor (DAgger on joint targets). STOP before pick until he has seen the pointing.
- 2nd student: falls 15-19 %, hands 59-63 cm, run kept (1.04 m/s); fails turning in the green. Kept in `logs/walk_point/distill1_weak/`.
- The teacher only crouched after arriving and turning. Now it walks the last 0.6 m and turns crouched (v6.8 does both well):
  falls 3.5 -> 0.2 %, hands 25.9 -> 22.2 cm, score 4.41 -> 3.81 (k=32, `logs/walk_point/teacher_crouch_walk.log`). Peak torque rose 0.75 -> 0.93: watch it.
- 3rd student (70 min, new teacher) = `walk_point_v0`: k=32 gate score 4.97, falls 2.6 %, hands 33 cm, run 1.08 m/s, peak torque 0.73
  (`logs/walk_point/v0_third_eval.json`). Weak: near points to the right (3-4 falls of 32), mid-distance walk slower (0.59 m/s, was 0.76).
- Web restarted 15:24 on 9017/9021 with it active. Fixed points tried through the WebSocket: 1.5 m ahead, then 0.6 m to the left, hands at 16-24 cm.
  The clicks on the map themselves are still untried.
- RUNNING since 15:30: RL chain `walk_chain.py --stage walk_point`, 30 min blocks, log `logs/walk_point_chain.log`,
  folder `policies/g1edu_antagonist_walk_point_chain/` (STOP file there to stop). Gate k=32, peak_torque is now guarded.
- WAITING for José to see the pointing. Do not start pick.

## 1. What José asked for

- The blue band is APPROVED: `g1edu_antagonist_walk_far_v17` ("por ahora esta etapa está muy bien"). Smoothing touches later.
- **Now: walk and point**, from v17. Left target = left hand, right target = right hand. Many random points in the green zone; the hands get ever closer. First he wants to SEE the hands pointing at the place.
- Choreography: a random angle, a point in the blue (walk), then one entering the green (the hands take over). One smooth domain: outside = legs, nearer = hands and feet together, very near = fingers (later).
- Points in a slice of the green CYLINDER, 0-20 cm above the floor for now. Keep z varied: he fears a flat policy that cannot go up later. Desk height = a later specialised round.
- Smooth, and with no order STILL ("que se quede quieto y no ... pegando saltos").
- After this: **pick** (fingers; left/right magnitude = hand opening). Do not start it before he has seen the pointing.
- Answered: fingertip touch IS a network input (10 sensors, 5 frames of history). No reward uses it yet. In the floor test the 8 long fingers read strongly, the thumbs almost nothing in that pose.

## 2. State right now

| What | State |
|---|---|
| Distillation, 2nd try | RUNNING since 12:48, 40 min, detached: ends about 13:30. Log `logs/walk_point/distill1.log`, output `policies/g1edu_antagonist_walk_point_v0/` (written only at the end) |
| Its gate | The old session's watcher was to write `logs/walk_point/v0_eval.json`. If it is missing, run the gate by hand (section 4) |
| Local chains | None running. walk_far's is stopped on purpose (`STOP` file in its folder) |
| Kaggle `walk-far` version 5 | QUEUED since 06:07. Only polish of the approved stage (new speed rewards, base v17). 9.9 h of GPU left until 2026-12-12. Output would go to `logs/kaggle_walk_far5/`; nobody will be watching it |
| Viewer 9017/9021 | Running from `-hands` with the OLD code. Needs a restart to load the new map clicks (section 5) |
| Git | NOTHING committed in either worktree. The `giar` repo is public: commit or push only if José asks |

## 3. What was tried

Gate `legged_gym/scripts/walk_point_eval.py`, lower is better. 16-24 robots per case, so differences of ~0.3 are noise.

| | score | hand to point | run at the edge | falls |
|---|---|---|---|---|
| v17 (start) | 8.86 | 73 cm | 1.0 m/s | 0 |
| RL alone from v17, 15 min | 9.37 | 66 cm | 0.4 m/s | 0 |
| Teacher, first version | 4.23 | 25 cm | 1.0 m/s | 0.4 % |
| Student of it (`logs/walk_point/distill0_failed/`) | 14.48 | - | 1.0 m/s | 51 % (near the points; far ones 0) |
| Teacher, memoryless (current code) | 4.52 | 27 cm | 1.08 m/s | 3.2 % |

- The teacher (`mjlab_tasks/antagonist/point_teacher.py`): v17's legs far, `g1edu_hands_v6_8` near (it takes a height command and crouches to 0.40 m), arms by a table inverse kinematics (`logs/walk_point/arm_table.pt`).
- The first student probably failed because the teacher had timers and filters the student could not see. Not proven. The current teacher decides from the present state only.
- The current teacher leaves the hands at 18-19 cm with the point ahead, 34-44 cm when it must turn 90-180 deg first; most of its falls are in the turns and in fixed spots coming from the blue.

## 4. Next steps

1. Read `distill1.log` (student falls should go down; the loss was 0.03 at the start) and the gate of `walk_point_v0`:

       cd /Users/josetabuyo/Development/GIAR/RobotUniversityGiar-antagonist
       SIMULATOR=mjlab PYTHONPATH= /Users/josetabuyo/Development/GIAR/RobotUniversityGiar/.venv-mjlab/bin/python \
         legged_gym/scripts/walk_point_eval.py --k 16 --checkpoint policies/g1edu_antagonist_walk_point_v0/train_checkpoint.pt --out logs/walk_point/v0_eval.json

2. If it is good (few falls, hands near the teacher's 27 cm, run kept): RL blocks from it. The chain evaluates the base, warms up the critic, and installs accepted blocks as `g1edu_antagonist_walk_point_v<k>`, linked into `-hands`:

       SIMULATOR=mjlab PYTHONPATH= nohup nice <python> -u legged_gym/scripts/walk_chain.py --stage walk_point \
         --base policies/g1edu_antagonist_walk_point_v0 --minutes 30 --std_max 0.12 --entropy_coef 0 >> logs/walk_point_chain.log 2>&1 &

   Watch that the run is not lost (it was in the RL-only trial), `hand_m`, `fall_rate` and `step_rate`.
3. If it still falls: distil longer from its own weights (`legged_gym/scripts/point_distill.py --start ... --out ...`), or make the turns gentler in the teacher. `logs/tools/tv.py "[dict(LEAN=.3), ...]" 16` compares teacher variants.
4. Kaggle: `kaggle/antagonist_walk/build.py --stage walk_point --dataset jostabuyo/rugiar-antagonist-base` (put the new base in that private dataset first; it holds v17 now). Trick that worked twice: start Mac and Kaggle from the SAME base and ADD both gains, base + 0.75 (a - base) + 0.75 (b - base), `logs/tools/sum.py`. Averaging gave nothing.
5. Show José: section 5.

## 5. Showing it in the web

- `walk_point_v0` needs a symlink in `../RobotUniversityGiar-hands/policies/` (the chain only links the versions it accepts). Its meta.json already says `"stage": "walk_point"`.
- Restart the EXISTING server on the same ports (never a second one), from `RobotUniversityGiar-hands`: `rugiar_driver_mjlab.py --task Rugiar-G1Edu-Antagonist --policy name:path ... --active name --control_port 9017 --viser_port 9021`. `ps -o command= -p $(lsof -tiTCP:9017 -sTCP:LISTEN)` gives the present command line.
- New there: click on the map leaves a point fixed in the world (click = both hands, Shift + click = left, right click = right, button to clear) and it shows the cm from each hand to its point. Tested in the adapter (`tests/test_two_sticks.py`, 11 pass); the clicks themselves have NOT been tried in a browser.
- The keyboard always pushes to the blue edge; the green is reached with the clicks or an analogue stick.

## 6. Code map

- `mjlab_tasks/antagonist/` (symlinked into `-hands`): `target_command.py` (`_resample_point`, `give_place`, `hand_share`, `aim_w`, `stop_level`), `mdp.py` (`point_reach`, `point_dir`, `still_*`), `g1_edu_antagonist_env_cfg.py` (`_walk_point_cfg`), `point_teacher.py`, `point_distill.py`.
- Tests: `tests/test_walk_point.py`, `tests/test_walk_far.py`, `tests/test_walk_two_turn.py` (36 pass). They do not cover the teacher.
- `-hands`: `legged_gym/control/{mjlab_adapter,service,transport}.py` (`set_hand_point`, `POINT_STAGES`), `web/app.js`, `web/index.html`.
- `logs/tools/`: helper scripts (ignored by git). `rf.py` refreshes the viewer's policy list without a restart, `st.py` its status, `tab.py` prints a walk_far gate file.

## 7. Known weak points of v17, for the later polish

1.0 m/s with 1.5 asked; a fixed spot behind is reached without finishing the turn; with no order it drifts ~0.3 m in 8 s and has a foot in the air 25 % of the time (both with the training pushes).
Plain RL blocks stopped improving it (Mac blocks 25-38 all rejected, Kaggle version 4 a tie), also with the speed rewards changed on 2026-12-08 06:00 (`rel_std` 0.4, `rel_edge` 0.35), which walk_point inherits.

## 2026-12-13: grasp chapter and hand pull (state before the macOS reboot)

- Grasp chapter (`experiments/antagonist-grasp-sphere` in the hands worktree): noise_std 0.2,
  lr 5e-5, no anchor, spheres 0.05-1.0 m, from point_volume_v6. Both seeds (s501, s502) did
  not beat v6 (v6 score 5.85-5.94, hand 0.40 m, at z=1.0 m hand 0.66 m; best cut s502 it200
  score 9.8, hand 0.51 m). No v7 installed. The noise alone does not take the hands to the ball.
- `--hand_pull N ITERS` (external spring palm -> point, fading to 0) added to mjlab_train.py.
  First chained run crashed at the critic warm-up (`state` not bound yet); fixed and smoke-tested.
  NOT relaunched because of the reboot.
- Next step: relaunch the pull test (one training line):
  `nohup logs/tools/after_grasp_pull.sh 0 > logs/point_volume/pull.log 2>&1 &`
  (pid 0 = start now; it picks the newest point_volume policy, v6). Then judge it against v6;
  if it does not help, the tutor -> student DAgger (point_teacher/point_distill) is the next idea.
- Web driver (hands worktree, 9017/9021): restart with the command in the hands AGENTS/summary,
  `--active g1edu_antagonist_point_volume_v6`.
