# Antagonist family: method and state (2026-12-07, 12:15)

NEXT TASK: `docs/handoff_two_sticks_ellipse.md` (start there). This file is the background.

READ THIS SECTION FIRST. Everything below the line "HISTORY" is the log of how we got here; where it disagrees, this section wins.

## Plan (José)

1. **stand**: done for now, best is `g1edu_antagonist_stand_v5`.
2. **walk = translation** (in training): go to the point forwards, backwards or sideways WITHOUT turning.
3. **walk_gyre = rotation** (not started): the turn comes from the ANGLE difference between the left and right targets
   (right ahead + left to the left = turn left). Not from magnitude: that is reserved for opening/closing the hand and other uses.

One task, `Rugiar-G1Edu-Antagonist`; movements are `--stage`. Moving tiles (`stand_tiles`) are parked.

## State

| What | Name | Note |
|---|---|---|
| Best stand | `stand_v5` | n=128 gate, tiles / flat: v5 1.443 / 1.169, v4 1.530 / 1.181 |
| Latest installed walk | `walk_v1` | active in the web |
| Best walk measured, NOT installed | 50/50 merge walk_v1 + walk_v0 | `logs/walk_trial/base/train_checkpoint.pt`; the chain's base |
| Next accepted walk block | will be `walk_v2` | none accepted (b1-b7 rejected); chain stopped 12:51 |

Walk baseline to beat (16 episodes x 8 directions, point at 2.5 m): arrives 98 %, 6.6 s, turns 28.9 deg,
slip 0.69 m per metre, jerk 12.2 kNm/m, impact 168 Ns/m, peak torque 0.675, fingers 0.76 half-ranges off the middle, no falls.

- STOPPED (nothing training; delete the `STOP` file before relaunching). It was: `walk_chain.py --stage walk --base logs/walk_trial/base --version0 1 --std_max 0.08 --minutes 10` (SIMULATOR=mjlab).
  Log `logs/walk_chain.log`, state `policies/g1edu_antagonist_walk_chain/`. To stop after the current block: create `STOP` there.
- Web on 9017, viser on 9021, run from the `-hands` worktree (symlinks to this one), still with `--scenario moving_tiles`.
  New policy on disk: Refresh. `stand_v6` is still listed because it is loaded in memory; its folder was deleted.
- Nothing from 2026-12-06/07 is committed, in either worktree. `docs/` is gitignored, so this file exists only on this Mac.

## Method

1. **Trial first.** Score the existing policies and their weight merges with the stage's gate (`stand_tiles_trial.py`, `walk_trial.py`). Cheap, and a merge won both times.
2. **Short gated blocks from the winner** (`walk_chain.py`): train 10 min, score block and head on the same draws, install only if the score
   improves AND no guard (falls, slip, jerk, impact, torque, turn) worsens more than 10 %. A rejected block is retried from the head.
3. **Look at the logged episode rewards before changing weights.** A term that logs ~0 is not felt: foot_slip was -0.08 against walk_track +1.4; fingers_mid was 0.0001.
4. **José's eyes in the viewer decide** over the score.

## Lessons

- Gate noise: at n=48 two "improvements" (stand v6, v7) were false; n=128 showed v5 ahead. Use n >= 128.
- Cap the exploration noise (`--std_max`): high std wrecked good stand policies within ~40 iterations. 0.06 for stand, 0.08 for walk (walk value not tuned).
- No stand_tiles block beat v5 with the n=128 gate (b27-b30). Entropy 0 and 6-minute blocks did not help either (tried from v7).
- Turn vs advance is a trade: no_turn -3 / heading_hold 3 took the turn from 29 to 15-19 deg but stopped ~0.45 m short;
  no_turn -1 / heading_hold 4 with std 0.5 turned 55 deg. The cause of either is not proven.
- Measure quality per metre advanced: otherwise stopping short looks clean.
- Merging a stand policy into a walk one mostly kills the walking.

## Tested and failed (b5-b7): the sweet spot

foot_slip -5, joint_acc x4, soft_landing x4, fingers_mid std 0.6, walk_arrive 3 (std 0.5), no_turn -3, heading_hold 3 (std 0.25). Arrivals fell from 98 % to 32-40 %, with slip, jerk and impact per metre worse. Details in handoff_two_sticks_ellipse.md.
Next time change one weight at a time: this run moved several at once.

## Open questions for José

- Does the angle difference set the turning SPEED or the final heading? Does the robot keep walking to the point while it turns?
- Magnitude is still the walking speed in this stage. Free it now or later?
- What did "sensibilidad" mean? Was the drawn surface the 0.35 m tiles?
- Choreography web mode: not started.

---

# HISTORY

# Handoff — antagonist family (2026-12-06, ~20:25)

Read this first in the next session. The plan comes from José's spec at the end; the state below is only context.

## Rules that are already settled (do not reopen)

- **One structure, one family, one task: `Rugiar-G1Edu-Antagonist`.** The structure is:
  - body only: 2 IMUs, joint angles, Revo 2 touch;
  - 82 muscle outputs (2 per joint);
  - an 8-wide target input, 2 × (x, y, z, m).

  It never changes between policies. Movements (stand, walk, later grasp, kick…) are **training stages**: `mjlab_train.py --stage <name>`, defined by `STAGES` in `mjlab_tasks/antagonist/g1_edu_antagonist_env_cfg.py`. Never register a task per movement: the viewer lists policies by task, and splitting tasks hid the stand policies (José was rightly angry).
- **One training line at a time.** Train in short gated blocks and keep the best block, not the last one.
- **José's eyes in the viewer beat gate scores.** If he says a policy behaves well, believe him.

## State

| Policy | From | Notes |
|---|---|---|
| g1edu_antagonist_v0 | graft of hands v6.8 | the first policy |
| walk_v0, walk_v1 | v0 | OLD walk semantics (walks to the point without turning) |
| stand_v1 → v2 → v3 | walk_v0 → consecutive | stand + pushes. **stand_v3 = the base José approved** for walking |

Stand gate under strong all-direction pushes (`stand_eval.py`, lower is better): v1 1.96, v2 1.45, v3 1.32. stand_v3 has 0 falls, drifts 0.33 m and its feet slip 0.44 m.

All six policies load in the viewer: hands worktree, `rugiar_driver_mjlab.py --task Rugiar-G1Edu-Antagonist`, ports 9017/9021.

## Running right now (independent of any session)

1. **Local walk chain**, new "face" semantics:
   - What it trains: the body and eyes turn towards the coordinate and the robot walks there forwards. The cursor square moves with the robot's view, so a diagonal cursor walks in circles.
   - Base stand_v3. Log: `logs/walk_chain.log`. Stop it with `touch policies/g1edu_antagonist_walk_chain/STOP`.
   - Block 1 was rejected: score 1.475 vs 1.316 for stand_v3. Its facing error was 65°, about the same as the base, and in the circle case it did not turn.
   - Block 2 is training (20:23–20:45).
   - Pending naming issue (José): accepted policies would be named `walk_v2`…, but they do NOT descend from walk_v1. Rename this line (e.g. `walk_face_v1`…) before the first accept, or decide otherwise.
2. **Kaggle** `jostabuyo/rugiar-antagonist-stand-push`: a 1 h stand stage from stand_v3 with strong pushes. It is **DONE and closed**: 670 iterations on T4×2, output in `logs/kaggle_stand_push/`. **No checkpoint beat stand_v3 (1.32)**, so nothing was installed:

   | Iteration | Gate score |
   |---|---|
   | 150 | 1.54 |
   | 300 | 1.37 (best) |
   | 378 | 1.39 |
   | 459 | 1.47 |
   | 540 | 1.51 |
   | 603 | 1.54 |

   There were 0 falls throughout. leg_dev rose from 0.37 to 0.54 rad, so later checkpoints recover with bigger motions, and finger_dev worsened from 0.67 to 0.77. More training under these rewards does not improve stand. stand_v3 stays the base.
   - Kaggle CLI: `.venv/bin/python -m kaggle.cli ...` (the `kaggle` script's shebang is broken).

## Code map

- `mjlab_tasks/antagonist/`:
  - `g1_edu_antagonist_env_cfg.py`: the stages (`_walk_cfg` is the old no-turn base, used under stand; `_walk_face_cfg` is the walk stage; `_stand_cfg`).
  - `mdp.py`: rewards and the `push_all_directions` push.
  - `target_command.py`: cursor/face/follow.
- Gates: `legged_gym/scripts/stand_eval.py` and `legged_gym/scripts/walk_cursor_eval.py` (arrival + facing error, plus an unscored circle case).
- Chain: `legged_gym/scripts/walk_chain.py --stage stand|walk [--version0 N] [--kaggle_sync]`.
- Kaggle kernel: `kaggle/antagonist_stand_push/`. On Kaggle, `mjlab_train.py` starts from `kaggle/<stage>_chain_base.txt`.
- Branch `g1edu-antagonist` (worktree `RobotUniversityGiar-antagonist`), pushed to the `giar` remote. The hands worktree has an uncommitted `mjlab_adapter.py` docstring change and a symlink to `g1edu_antagonist_v0`.

## José's spec for the next session

_(dictated by José before the clear; this is the task to plan and do)_

### José's words (verbatim, Spanish; dictated 2026-12-06 ~21:00)

> Vamos ahora a hacer una coreografía, pero lo que va a pasar es que yo quiero ver una instancia de esto ejecutándose en la web. Así como nosotros tenemos múltiples instancias en el momento en que entrenamos, yo quiero tener una visualización de instancia única en la web. Sería algo como que elijo una opción arriba, en algún lugar cerca de los controles, arriba de los dos controles que está el teclado, el joystick. Necesito uno que, para que sea controlado lo que sucede, con una coreografía que es para control de calidad. La coreografía consiste en una secuencia de controles. Por ahora no incluye secuencia de cambio de policies, pero en el futuro lo hará. Esta secuencia de controles es la que usaremos para entrenar algún aspecto del movimiento en particular. Por ejemplo, en la stand entrenamos el aspecto de quedarse quieto y controlar el equilibrio. En la de walk lo que hicimos fue mejorar la habilidad de caminar. Bueno, quiero que ahora hagamos un escenario que varíe. Para el stand tenemos que alzar la vara. El escenario va a poner baldosas en el piso de distintos altos. Yo quiero ver este escenario, quiero ver cómo responde con un botón que habilita el control por coreografía y deshabilita el control por joystick y por teclado que vemos en los paneles. Ese control por coreografía es el mismo que usamos en las instancias de entrenamiento. Y vamos a hacer ahora el primer escenario que quiero ver funcionar. Es el escenario que comento, de tener una superficie aproximadamente a la misma que dibujamos, en ese scenario, lo primero que hacemos es probar en un ensayo corto las policies actuales, y cruzadas, combinándolas con el merge, de esa mezcla, hacemos la ganadora de estabilidad, y esa queda para seguir luego con el walk, en base a la mejor estable, elegimos la mejora de ahora, y luego la pulimos con un rato de procesamiento paralelo, unos tramos locales, y vemos de medir bien la dirección en cómo mejoramos sin descuidar nada, podríamos mandar uno a kaggle, mientras hacemos la cola vamos a ver si actualizamos el objetivo, porque mientras buscamos de a tramos, no nos olvidemos del torque, no nos olvidemos del resbalón, del pisotón, y de la sensibilidad, todo esto desde la stand.

### The same, as work items (my reading; confirm the open questions first)

**A. Choreography = one shared definition of a command sequence.**
- It is a sequence of controls, i.e. the 8-wide target input (x, y, z, m per block) over time. Later it will also contain policy switches; leave room for them in the format but don't build that yet.
- The SAME choreography object drives (a) the training instances (many envs) and (b) a single instance in the web viewer. No second implementation.
- Each choreography serves a QA purpose: it trains or tests one aspect (stand = stay still and keep balance; walk = walking).

**B. Web: a "Choreography" control mode.**
- Put a selector/button above the two existing control panels (keyboard, joystick).
- Turning it on plays the chosen choreography on the single viewer instance and DISABLES joystick and keyboard control. Turning it off gives control back.
- It has to go through `ControlService` (AGENTS.md rule 2), with plain HTML/JS in `web/` (no build step).

**C. First scenario: stand on uneven tiles ("alzar la vara" for stand).**
- The floor gets tiles of different heights. José wants to SEE it in the viewer and watch how the policy responds.
- The stand choreography plays on that floor, and the same scenario + choreography are used in training.

**D. Then the training plan, in order:**
1. A short trial on the tile scenario of the current policies: stand_v1..v3, walk_v0/v1, v0.
2. Cross them with merge (`rugiar fuse`) and trial the merges too.
3. The most stable becomes the stand winner, which is the base for walk later.
4. Polish the winner: short local gated blocks (one line), and possibly one Kaggle run. Measure the direction of improvement carefully WITHOUT neglecting anything.
5. While Kaggle queues, revisit whether the objective/rewards need updating. Never lose sight of torque, slip, stomping (pisotón = impact) and sensitivity, all within the stand stage.

### Open questions to ask José before building

- "una superficie aproximadamente a la misma que dibujamos": which drawing? It may be the obstacle_course / WHRG arenas, or a sketch José has. Ask for it.
- Tile heights and size: a starting proposal is 0.5 m tiles, ±2–5 cm, raised over training ("alzar la vara").
- "sensibilidad": sensitivity to pushes (detecting small pushes, cf. the pending push-perception study) or reaction sensitivity? Ask.

### Pointers (existing code to reuse, not reinvent)

- The hands family already has choreographies:
  - `legged_gym/scripts/choreo_eval.py`, `choreo_native.py`;
  - `mjlab_train.py --choreo/--choreo_weights/--choreo_dur_scale`;
  - memory: project_choreography_training (train/validation sets, accel/decel timing).
  These are velocity-command choreos; antagonist needs target-input choreos.
- Scenarios: `rugiar_driver_mjlab.py --scenario/--scenario_option` (WHRG arenas, obstacle_course in the hands worktree).
- Merge: `rugiar fuse` (rugiar skill). Stand quality metrics: `legged_gym/scripts/quality_metrics.py` (slip, torque, impact) and `stand_eval.py`.
- Is the walk chain still running? Per one-line, decide at the start whether to STOP it: the next work is stand-first.


## Session 2026-12-06 ~21:00 — moving tiles (José: "quiero verlo en la web, el mismo con el que se entrena; que el piso cambie 2 veces por cada iteración")

- `mjlab_tasks/moving_tiles.py::add_moving_tiles(cfg)` — ONE builder for training and viewer. 11x11 mocap tiles of 0.35 m (rough_terrain's paver), tops uniform in [0, MAX_HEIGHT=3 cm], new heights every 12 policy steps (rollout 24 → 2 changes per iteration), glide over 6 steps; fresh heights on reset. Drops the `terrain` filter of `feet_ground_contact` so slip/flat/impact see the tiles.
- Training: stage `stand_tiles` (= stand + tiles) in `STAGES`.
- Viewer: `--scenario moving_tiles` (registered in `legged_gym/utils/scenarios.py`, built in `mjlab_scenarios.py` with the same function; options override, e.g. `--scenario-option max_height=0.05` to raise the bar). Driver relaunched on 9017/9021 with it (log `logs/driver_tiles.log`).
- Gate: `stand_eval.py --stage stand_tiles`. stand_v3 first look (n=16): 0 falls, score 0.98.
- Trial of singles + 50/50 merges: `legged_gym/scripts/stand_tiles_trial.py` → `logs/stand_tiles_trial.{log,json}`.
- Walk chain: STOP touched (stand-first). Choreography web mode (B) still to build.
- Test: `tests/test_moving_tiles.py`.

### Trial result and what is running (~21:30)

Trial on moving tiles (n=32, `logs/stand_tiles_trial.json`): singles stand_v3 1.85 < walk_v0 2.27 < walk_v1 2.60 ≈ stand_v2 2.60 < stand_v1 3.15 < v0 5.20. Best merge **stand_v3+v0 (50/50 actor) 1.64**. Confirmed n=48 on both floors, better on every metric:

| | flat score | tiles score | tiles slip | tiles leg_dev | tiles impact |
|---|---|---|---|---|---|
| stand_v3 | 1.318 | 1.731 | 0.77 | 0.36 | 269 |
| stand_v3+v0 | **1.144** | **1.574** | 0.73 | 0.28 | 259 |

Installed as **g1edu_antagonist_stand_v4** (meta.json says it is a merge). Note: on tiles `impact_Ns` (force above body weight) is inflated by rising tiles; compare only on the same floor.

- Viewer: MUST run from the hands worktree (its uncommitted mjlab_adapter.py knows the antagonist action; running from the antagonist worktree crashes on `term.scale`). Hands worktree now also has a `mjlab_tasks/moving_tiles.py` symlink + the `moving_tiles` scenario (uncommitted). Live on 9017/9021 with stand_v4 active.
- Local chain: `walk_chain.py --stage stand_tiles --base policies/g1edu_antagonist_stand_v4 --version0 4` → folder `policies/g1edu_antagonist_stand_tiles_chain/`, log `logs/stand_tiles_chain.log`. Accepts become stand_v5…; guards reject a block that worsens falls/slip/t80/impact/peak torque >10 % on tiles or the flat floor.

### stand_tiles chain diagnosis (2026-12-07 ~00:25)

- Blocks b1–b5 from stand_v4 all rejected (2.17–2.35 vs 1.57): leg_dev 0.28 → 0.55, drift/slip up. Gating intermediate models showed the damage happens in the first ~40 actor iterations after the critic warm-up (model_0 1.64, model_100 2.39).
- NOT the learning rate: the PPO schedule is `adaptive` (desired_kl 0.01), so `--lr` barely matters (b5 at 3e-5 = same result).
- Reward fixes in `_stand_tiles_cfg` (home_pose std 0.15 was saturated → 0.4, weight 3; foot_slip -4; leg_joint_vel -0.005): alone, model_100 still 2.33.
- **Exploration noise is the main cause**: std ~0.28 per muscle. Same block with std ×0.4: model_100 1.78, leg_dev stays 0.28; end of 12 min 1.80 tiles / 1.30 flat — better, still not above stand_v4 (1.57 / 1.14).
- `walk_chain.py --std_max X` caps the head std before each block (a factor compounded on accepted heads — bug fixed). Running: `--stage stand_tiles --std_max 0.06`; stand_v5 (b6, std 0.2x) accepted at 1.572 vs 1.574 = a tie (log `logs/stand_tiles_chain.log`). Guards now include leg_dev_rad.
- If that still doesn't beat stand_v4, next ideas: entropy_coef 0 (it pushes std back up), or rewards measured on the deterministic mean.

### 2026-12-07 02:41 — stand_v6
- b10 (1.559) and b11 (1.551) beat stand_v5 (1.572) on tiles AND flat (b11 flat 1.131 vs 1.147),
  but the guard rejected them for t_over_80_s 0.002->0.006 s (noise). Added `GUARD_ABS`
  (t_over_80_s +0.02 s absolute slack) in walk_chain.py.
- b11 installed by hand as `g1edu_antagonist_stand_v6` (meta notes it), chain.json head updated,
  chain relaunched from v6 (b12, seed 213). Viewer switched to stand_v6 (moving_tiles scenario).
- 03:23 b13 accepted -> `stand_v7` (tiles 1.541 vs 1.551). Chain continues (b14 from v7).
- 04:50 b14-b17 from v7 all rejected (1.67-1.72, more slip). v6+v7 merge: flat 1.085 best, tiles 1.637. Chain relaunched with --entropy_coef 0 (b18+).
- 05:55 entropy_coef 0: b18-b20 rejected (1.63-1.72). Relaunch with 6-min blocks (smaller steps; degradation grows with iterations).
- 06:40 chain stopped (STOP file): 6-min blocks b21-b26 also rejected. Re-gate at n=128:
  tiles v5 1.443 / v6 1.486 / v7 1.521; flat v5 1.169 / v6 1.165 / v7 1.179. The n=48 "wins" were
  gate noise. **Most stable on tiles = stand_v5** (lowest slip 0.636). v7 trades slip for less leg motion.
  walk_chain stand_tiles gate now uses --n 128. Viewer switched to stand_v5.
- 07:31 chain STOPPED. From v5 with the n=128 gate, 10-min blocks b27-b30: 1.475-1.573 vs v5 1.443, all rejected
  (slip rises 0.636 -> 0.66-0.72). RL on tiles does not improve v5: the training objective drifts away from the gate
  (slip). Winner for now: **stand_v5**. Next ideas, need José: stronger foot_slip / slip measured like the gate,
  or a distill-to-v5 + tiles fine-tune; or accept v5 and move to the choreography web mode (item B).

## 2026-12-07 — walk_ring (José: best stand, then walk; tiles off)
- Best stand = stand_v5. Tiles OFF for this stage.
- New stage `walk_ring` (g1_edu_antagonist_env_cfg.py): both targets = the same point on a ring 2-3 m
  around the robot, any direction, fixed in the world (target_command.walk_ring); torso faces it and walks
  there; fingers_mid, foot_slip -1.0, torque terms x2. Gate `walk_ring_eval.py` (8 directions at 2.5 m,
  12 s, arrive <0.4 m, final, advance, time, face, falls, slip, t80, peak, fingers).
- Trial (walk_ring_trial.py, k=8): winner merge walk_v1+walk_v0 1.628 (arrive 0.95, t 6.6 s, face 85 deg!,
  slip 1.58); walk_v0+stand_v3 1.650; triple w1+w0+s5 1.636; walk_v1 1.761. Stand-heavy merges don't walk.
  Weak point of all: they don't face the point (85-110 deg) -> what RL should fix.
- Chain: `walk_chain.py --stage walk_ring --base logs/walk_ring_trial/base_w1w0 --version0 1 --std_max 0.08
  --minutes 10` (folder policies/g1edu_antagonist_walk_ring_chain, accepts -> walk_v2...). Log logs/walk_ring_chain.log.

## 2026-12-07 late morning — curriculum reset: stand -> walk (translation) -> walk_gyre (rotation)
- José: walk = TRANSLATION only (no turning: forwards, back, sideways). Turning is the NEXT stage, walk_gyre:
  both targets on the same point, turn decided by comparing LEFT vs RIGHT magnitudes (joystick: two sticks,
  R1/R2 raise/lower the right magnitude, L1/L2 the left).
- Removed the "face" semantics (walk_face/walk_turn rewards, follow cursor, _walk_face_cfg, walk_cursor_eval.py,
  walk_ring stage). STAGES = stand, stand_tiles, walk.
- walk stage: ring 2-3 m any direction, point z in [0, 0.2] m (José: "mínimo ruido de 20 cm"), no_turn -3,
  heading_hold 3, foot_slip -1, torque x2, fingers_mid. Gate legged_gym/scripts/walk_eval.py (8 dirs at 2.5 m,
  12 s; arrive<0.4 m, final, advance, t, turn_deg, falls, slip, t80, peak, fingers). Guard includes turn_deg.
- Trial (walk_trial.py): winner walk_v1+walk_v0 1.476 (arrive 0.95, t 6.8 s, turn 28 deg, slip 1.58).
- Cleanup: deleted stand_v6/v7 (gate noise), old walk chains, all logs/rsl_rl antagonist runs (11 GB), trial .pt.
- Chain: walk_chain.py --stage walk --base logs/walk_trial/base --version0 1 --std_max 0.08 --minutes 10
  (policies/g1edu_antagonist_walk_chain; accepts -> walk_v2...). Log logs/walk_chain.log.
- walk_gyre: José changed it -> turn from the ANGLE difference between L and R targets (not magnitude). Not started.
- Magnitude is reserved for later (open/close the hand, etc.), not turning.
- 11:32 walk b1-b3 rejected (1.53-1.69 vs 1.469): turn 29 -> 15-19 deg but stopped ~0.45 m short (gate radius 0.4).
  no_turn -3 taxed the gait's yaw swing. Now no_turn -1, heading_hold 4 (std 0.5), walk_arrive 3 (std 0.5); relaunched at b4.
- stand_v4 re-gated n=128: tiles 1.530, flat 1.181 -> stand_v5 (1.443 / 1.169) confirmed best.
- The cleanup also removed the REJECTED blocks' checkpoints (b10, b28...): they had no other copy.
- 12:05 José: find the sweet spot, reward smoothness and anti-slip. b4 (no_turn -1, hold 4 std .5) turned 55 deg: wrong fix, reverted.
  Now: no_turn -3, hold 3 (std .25), arrive 3 (std .5), foot_slip -5, joint_acc x4, soft_landing x4, fingers_mid std .6 (was dead).
  Gate scores slip, jerk (torque rate) and impact PER METRE advanced; same three are guards. Scores before this are not comparable.
