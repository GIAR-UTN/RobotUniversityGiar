# RUgiar control web + backend: architecture review

Date: 2026-12-13. Scope: `web/`, `legged_gym/control/`, `legged_gym/scripts/rugiar_driver_mjlab.py`
(worktree `RobotUniversityGiar-hands`, branch `neuro-lab`) and the training side in
`RobotUniversityGiar-antagonist` (`mjlab_train.py`, `mjlab_tasks/antagonist/`, `logs/tools/`).
Read-only review: no code was changed, nothing was restarted.

Paths without a prefix are in the hands worktree; `antagonist:` means the antagonist worktree.

## 1. Summary

1. **The web does not run the scene the trainer runs.** The driver builds the env from the task's
   default play cfg (stage `walk`), not from the stage of the policy on screen, and then
   re-implements the point sampler, order timing and constants inside the adapter. Measured on the
   live server: the driving policy was stage `point_volume`, and the "live rewards" chart was
   showing the 27 reward terms of stage `walk`. Section 4 lists every divergence found.
2. **A training run's scene is not recorded anywhere a program can read.** The CLI flags that
   define it (`--point_z_min`, `--order_fit`, `--hand_near`, `--brake_decel`...) end up in a log
   line and in prose in `meta.json`. The web cannot know what a policy was trained on, so it cannot
   reproduce it.
3. **Which scene is playing is page memory, not server state.** `L.watching` lives in `lab.js`; a
   reload forgets it while the server keeps the stimulus. That is the "robot moving under a
   leftover stimulus with an empty combo" José reported.
4. **The Training combo can stay empty after a reload**, by code reading (not reproduced in a
   browser): `lab.js` asks for the experiments before the socket exists, the error is swallowed,
   and nothing retries.
5. **The status broadcast is 31 KB at 9.6 Hz (300 KB/s per client)**, measured. 57 % of it is
   reward bins that are each sent about 20 times; another 25 % is static text and per-policy maps.
   An estimated 3 KB per tick is enough.
6. **Page load itself is not slow on the server side**: every static file is served in under
   30 ms and every read RPC answers in 25-130 ms, even with a training using the CPU. What the
   user sees as slow load is sequencing (no loading phase, eager iframes, a burst of RPCs on the
   sim thread) and was not measured in a browser here; section 5.1 says how to measure it.

Proposed plan, in order: guard rails and the two small fixes (phase 0), loading phase plus
server-owned scene state (phase 1), status split (phase 2), the scene spec as the single source of
truth (phase 3), ES-module split of the frontend (phase 4), backend clean-ups (phase 5). Phases 1
and 3 are the ones that answer José's two main complaints; phase 3 is the largest.

## 2. Measurements

Taken 2026-12-13 against `localhost:9017`, read-only (`status` and other read RPCs, HTTP GETs). A
training run was using the CPU (load average about 11), so all timings are inflated.

| What | Result |
|---|---|
| Status broadcast | 48 messages in 5 s (9.6 Hz), 31.3 KB each, 300 KB/s per client |
| `live_rewards` in it | 17.6 KB (20 bins of about 880 B; a new bin every 0.1 s, so each bin is sent about 20 times) |
| `policy_created` + `policy_stage` + `policies` | 3.2 + 2.8 + 1.9 KB, for 63 policies, static between policy changes |
| `telemetry` | 3.0 KB, of which 2.4 KB is constant `label`/`note`/`unit`/`source` text |
| `training_jobs` | 1.5 KB (two external runs) |
| `walk_target` | 0.8 KB |
| `json.dumps` of one status | 0.29 ms; gzip would give 6.2 KB |
| `status` RPC round trip | 20-64 ms (the floor is waiting for the next sim tick) |
| `training_catalog` | 23-40 ms, 55 KB |
| `lab_experiments` | 39-45 ms, 9.4 KB |
| `system_info` | 74-130 ms |
| `list_families` | 87-133 ms |
| `lab_experiment_status` | 43-55 ms, 203 KB (the last run's result is embedded) |
| Burst of 5 read RPCs, as the page sends on connect | 136 ms in total |
| `GET /` | 124 KB, 26 ms |
| `GET /app.js`, `/lab.js` | 308 KB and 83 KB, about 10 ms each |
| `GET /docs/index.html` | 557 KB, 5 ms (fetched on every page load, see F8) |
| Headers | `Cache-Control: no-store` on everything, no compression |

Not measured: anything inside the browser (parse time, time to first paint, viser's WebGL start,
cost of `applyStatus` per message), and the in-process cost of `ControlService.status()` per sim
tick. Opening a browser was out of scope.

## 3. Current architecture

```
browser                                     driver process (rugiar_driver_mjlab.py)
-------                                     ---------------------------------------
index.html (2034 lines, 1090 of CSS)        uvicorn thread: ControlServer (transport.py)
  app.js  (6369 lines, classic script)        /ws  JSON {method, params, id}  -> queue.Queue
  lab.js  (1740 lines, one IIFE)              10 Hz broadcast of the latest status dict
  viser iframe  (port from /config)           static: web/, docs/, GET /config
  docs iframe   (/docs/index.html)          sim thread (viser viewer loop), per control tick:
                                              drain_commands -> ControlService.<method>
                                              service.tick(obs) -> safety, supervisor, lab.on_tick
                                              adapter.before_step -> pin command, random points,
                                                                     reward bins
                                              publish_status(service.status())
```

- **Transport**: `legged_gym/control/transport.py`. Allow-list `METHODS` (`:64-78`), commands
  queued and run on the sim thread (`:178-196`), `estop` first, status broadcast every 0.1 s
  (`:313-322`). Every request, including pure file reads, goes through the sim thread.
- **Service**: `legged_gym/control/service.py`, 1201 lines, about 60 public methods. `status()`
  (`:326-381`) assembles everything; `tick()` (`:1144`) is the control step.
- **Adapter**: `legged_gym/control/mjlab_adapter.py`. `MjlabWalkTargetAdapter` (`:393`) owns the
  antagonist command: sticks, fixed points, random points (`:689-794`), order fit (`:754-774`),
  per-stage patches (`:493-506`), live reward bins (`:183-222`).
- **Neuro lab**: `legged_gym/control/neuro_lab.py`. Activations, experiments (`:680`), pulses
  (`:290`), forces written straight to the sim (`:361`). Polled by the page with `lab_poll`
  every 100 ms (`web/lab.js:127`, `:211`).
- **Driver**: `legged_gym/scripts/rugiar_driver_mjlab.py`. `build_env` (`:442-458`) loads
  `registry.load_env_cfg(task, play=True)` (`:449`); `control_tick` (`:657-702`) publishes a full
  status every tick (`:697`).
- **Experiments**: `experiments/*/experiment.json`. Kind `training` entries carry `stages`, prose
  `rules`, and optionally `watch: {start: [{method, params}], stop: [...]}`, which the browser
  executes call by call (`web/lab.js:1055-1066`).
- **Trainer**: `antagonist:legged_gym/scripts/mjlab_train.py`. Builds the stage cfg (`:258-263`)
  and patches the command cfg from CLI flags (`:264-306`). Launched by
  `antagonist:logs/tools/portions.py:130-136`; `antagonist:logs/tools/live_snapshot.py` turns
  checkpoints into web policies.
- **Stage definitions**: `antagonist:mjlab_tasks/antagonist/g1_edu_antagonist_env_cfg.py`
  (`STAGES`, `:432`; `DEFAULT_STAGE = "walk"`, `:435`) and
  `antagonist:mjlab_tasks/antagonist/target_command.py` (`HandTargetCommandCfg`, `:48-191`;
  `_resample_point`, `:513`).
- **Worktree coupling**: `mjlab_tasks/antagonist` in the hands worktree is an untracked symlink to
  the antagonist worktree, so both sides do import the same task code. Policies are symlinked the
  other way (`portions.py:96-98`, `live_snapshot.py:135-137`), and the tools hardcode
  `../RobotUniversityGiar-hands/policies` and `ws://localhost:9017/ws` (`live_snapshot.py:42-43`).

## 4. Where the web and the trainer diverge

The principle: what the Training tab shows must be exactly what a training run of the selected
training would simulate. Today the two sides share the task code but configure it separately.

| Aspect | Training | Web today | Effect |
|---|---|---|---|
| Stage cfg, reward terms | `STAGES[stage]()` from `--stage` (`antagonist:mjlab_train.py:259-263`) | Default play cfg = stage `walk` (`rugiar_driver_mjlab.py:449`; registration in `antagonist:mjlab_tasks/antagonist/__init__.py`), then four cfg fields patched from the active policy's stage (`mjlab_adapter.py:501-503`) | Measured: policy of stage `point_volume` driving, reward terms shown are `walk`'s (`walk_no_turn`, `walk_heading_hold`...; no `point_reach`, `touch_bonus`, `ring_fit`, `run_bonus`, `still_feet`). The live reward chart and the reward table are a different reward function from the one being trained |
| Episode length, time-out resets | `point_volume`: 10 s (`antagonist:g1_edu_antagonist_env_cfg.py:395`) | Play cfg: 1e9 s (mjlab `env_cfgs.py:166`) | The web never shows the 10 s reset |
| Order length | `resampling_time_range` (6, 10) s (`env_cfg.py:396`), approach hold + stay (`:397`), or `--order_fit a b hold` on a 0.7 share of orders (`target_command.py:552-558`, `mjlab_train.py:281-289`) | Adapter's own `a + b*d0 + hold` on every order, defaults `SETTLE_FIT (1.34, 2.29)` + `ORDER_HOLD_S 1.0` (`mjlab_adapter.py:448-453`, `:711-727`), also typed as defaults in `web/index.html:1882`, changed live by `set_order_fit` | Three copies of the constants. At measurement time the live server had a=6, b=0, hold=2, set by hand to imitate the stage |
| Who resamples | The command term (`_resample_command`, `target_command.py:427`) | The adapter pins `time_left = 1e9` (`mjlab_adapter.py:510`) and draws points itself (`_next_random_point`, `:711`) | The trainer's sampler never runs in the web |
| Point distribution | Mix by share: no order 0.10, straight in the green 0.35, approach 0.40, rest far; one-hand 0.25; carried 0.7; half gap; jitter (`env_cfg.py:356-357`, `:400`) | Uniform over the figure's area, always both hands, never "no order", never an approach (`mjlab_adapter.py:715-718`) | Different scene |
| Heights | `walk_z` (0, 1.0), floor share `rel_low_z` 0.3 in (0, 0.2) (`env_cfg.py:391-392`); `--point_z_max/min/new` rewrite `walk_z`, zero the floor share, add a 0.4 share in the new slice (`mjlab_train.py:266-280`) | `uniform(0, z_max)`; `z_max` from `#random-zmax` (`web/index.html:1878`), from `experiment.json` (`1.0` or `0.2`), or from an MCP call; clamp `POINT_Z_RANGE (0, 1.2)` (`mjlab_adapter.py:441`) | No lower bound, no floor share, no new-slice share. The "lift" runs (0.3-1.0 m, no floor) cannot be shown |
| Points near the hands | A share `--hand_near` of the orders, with distance, up-probability and length (`mjlab_train.py:294-306`) | A boolean for every order; `HAND_NEAR_S = 3.0` duplicated (`mjlab_adapter.py:458`); `cfg.walk_z` swapped temporarily (`:736`) | Share and parameters not reproducible |
| Ball sizes | `rel_size (0.4, 1.0)`, `OBJECT_RADIUS 0.06` (`env_cfg.py:406`, `:415`) | `RANDOM_SIZES (0.4, 1.0)`, `OBJECT_RADIUS 0.06` copied (`mjlab_adapter.py:442-444`) | Same today, by coincidence of two literals |
| Braking | `--brake_decel` sets `cmd.brake_decel` (`mjlab_train.py:290-293`) | Never set | A brake-trained policy is asked different speeds in the web |
| Pushes | `push_robot` event; stage `stand` has its own (`env_cfg.py:210-215`) | Removed by play mode; this adapter has no `set_random_events` (no `random_events` key in the measured status) | Never shown |
| Sensor noise | `enable_corruption=True` (`env_cfg.py:120`) | Off in play | Never shown |
| Action noise (`--noise_std`) | Stochastic policy while training | Deterministic exported mean | Inherent; the UI should say so |
| "Reached" | Exam in `walk_point_eval.py` (`portions.py:63-70`) | `RANDOM_TOUCH_M = 0.12` counters (`mjlab_adapter.py:446`) | Two definitions of success |
| Provenance | Flags live in the launcher's command line; `meta.json` gets `stage` and a prose `trained_via` (`portions.py:91-94`, `live_snapshot.py:127-130`); the result file has no scene fields (`mjlab_train.py:675-682`) | Nothing to read | The web cannot answer "what was this policy trained on?" |
| Which scene is on | n/a | `L.watching` in page memory (`web/lab.js:1047`, `:1062-1065`); the `watch` steps are run by the browser | Lost on reload; a second client or the MCP changes it without the page knowing |

Not verified: whether the physics path is the same (the trainer runs `--native_physics` with 512
envs, the driver one env through the viewer) and the episode length of the stages other than
`point_volume`.

## 5. Findings, ranked by impact

### F1. The web env is not built from the selected training's cfg (critical)

Evidence: section 4, first five rows. The root cause is one line, `rugiar_driver_mjlab.py:449`,
plus the adapter compensating for it by hand (`mjlab_adapter.py:493-506`, `:689-794`). Every new
trainer flag needs a second implementation in the adapter, and nothing fails when one is missing.
It matters because José judges policies by watching them, and the reward curves he reads next to
the robot are not the ones PPO optimises.

**Done 2026-12-13 (first half of F1):** the driver builds its env from the active policy's
stage (`--stage`, default from its `meta.json`; `_stage_for_active_policy`), so rewards, episode
length and command cfg are the stage's; picking a policy of another stage relaunches the driver on
the same ports (`ControlService.stage_switch_requested`, ~8 s, the page shows the overlay). Still
open: the adapter's own point sampling and order timing (phase 3), and the play variant's missing
pushes and sensor noise. Tests: `tests/test_stage_env.py`.

### F2. A run's scene is not data (critical)

Evidence: `antagonist:mjlab_train.py:264-306` mutates the cfg from flags and prints;
`:675-682` writes a result without them; `portions.py:91-94` writes `meta.json` with prose. The
names `baby`, `brake`, `lift`, `shock` in run names and in
`experiments/antagonist-point-volume/experiment.json` (`rules`) are the only record. Without this
F1 cannot be fixed: there is nothing for the web to consume.

### F3. Scene selection and stimulus state live in the page (high)

Evidence: `web/lab.js:1047` and `:1062-1065` (`L.watching`); `web/lab.js:1055-1066` runs the
`watch.start` list from the browser; the server only knows `walk_target.random`. Also
`web/app.js:1026-1030`: the first status after a page load sends `request_switch` to the policy
this browser last used, so loading a page changes the robot. And `web/app.js:2544-2559`: the
Operation tab has a second control for the same stimulus, with `z_max` held in a DOM input.
Result: after a reload the button says WATCH while the scene is running, the combo is chosen from
the active policy's stage rather than from what is playing, and two tabs or the MCP can disagree.

### F4. The Training combo is not filled when the page loads on the Training tab (high, by reading)

Evidence: `web/lab.js:1738` calls `showTab` during script evaluation; with the saved tab `train`
that calls `startLab` (`:122-129`), which calls `loadExperiments` (`:1228`). At that moment
`boot()` in `web/app.js:6338` is still awaiting `/config`, so `ws` is null and `call` rejects
(`web/app.js:283`). The rejection is swallowed (`web/lab.js:1266`, `.catch(() => {})`).
`startLab` returns early on later calls because `L.open` is already true, and the only other
caller of `loadExperiments` is the end of an experiment run (`:1215`). So the combo stays empty
until the user switches tab and back. This was not reproduced in a browser; it should be the first
thing checked. The same pattern (`.catch(() => {})`) hides failures in about a dozen other places
in `lab.js`.

### F5. No loading phase; first paint is not coherent (high)

Evidence: `web/index.html` has no loading state for the page (the only spinner is the
family-switch overlay, `:180`). `boot()` (`web/app.js:6338-6367`) mounts the viser iframe before
the socket connects, so the robot is visible and moving before any panel has data. On connect the
page fires four RPCs (`web/app.js:385-389`), the lab fires four more, and each panel fills when
its own reply arrives.

### F6. Status payload: full state at 10 Hz (high)

Evidence: section 2. Causes, by size:
- `live_rewards` resends its last 20 bins on every status (`mjlab_adapter.py:180-181`, `:218-222`)
  so that a slow client loses none. A cursor would do the same job.
- `policy_created` and `policy_stage` are rebuilt for all policies every time
  (`service.py:336-340`).
- Telemetry carries its documentation text in every message (`service.py:408-474`).
- The status dict is built on every control tick, 50 Hz (`rugiar_driver_mjlab.py:697`), and four
  of five are thrown away by the 10 Hz broadcast (`transport.py:313-322`).
- The client's dedupe (`web/app.js:441-445`, comparing the whole JSON text) can never match now,
  because the reward bins and telemetry change every message, so `applyStatus` runs in full ten
  times a second, including `activeLabel.innerHTML` (`web/app.js:1051`).
- There is a second 10 Hz stream on top: `lab_poll` (`web/lab.js:127`), which also carries the
  reward terms per frame (`neuro_lab.py:268-275`). Rewards are therefore sampled twice per tick
  and sent over two channels.

### F7. Read-only catalogue calls run on the sim thread (medium)

Evidence: every method goes through `drain_commands` (`transport.py:178-196`). `system_info` and
`list_families` took 74-133 ms round trip against about 40 ms for a trivial call, which suggests
40-90 ms of work on the sim thread per call, that is, two to four control ticks stalled. This is
an inference from round-trip times, not a profile. `lab_experiments` reads nine JSON files from
disk on the sim thread (`neuro_lab.py:830-838`); `TrainingManager.status()` reads the live-run
files and log tails there every 2 s (`training.py:549-590`). None of these touch the adapter or
the supervisor.

### F8. Eager and uncached assets (medium)

Evidence: `web/index.html:1190` loads `/docs/index.html` (557 KB) in a hidden drawer on every page
load. `transport.py:144-148` sets `no-store` on everything, so nothing is revalidated cheaply
either. On localhost the transfer cost is small (section 2); the docs iframe still costs a full
document parse and layout next to the WebGL view.

### F9. Frontend structure (medium)

Evidence:
- `web/app.js` is one classic script of 6369 lines with about 270 top-level `let`/`const` and
  about 220 functions sharing one scope; `web/index.html` carries 1090 lines of inline CSS.
- `lab.js` is an IIFE but depends on app.js through implicit globals, probed with `typeof`:
  `latestStatus` (`web/lab.js:79`, `:450`), `call`, `openPolicyInfo`, `closePolicyInfo`
  (`:91-92`), `renderPolicyInfo`, `renderWeightFingerprint` (`:1638-1640`). app.js calls back
  through `window.openLab` (`web/app.js:495`).
- State has three owners with no rule between them: the server (status), `localStorage` (14 uses
  in app.js: policy order, last policy per family, panel order, controller choice, training form;
  2 in lab.js), and the DOM (`#random-zmax`, `#order-a`, checkboxes read with `.checked` at send
  time, `web/app.js:2544`).
- Rendering is driven by "a status arrived", with hand-made dedupe keys per panel
  (`renderedPolicyNames`, `renderedTrainingJobsKey`, `L.pickerKey`).
- `send()` is fire-and-forget: errors from the server only reach `console.error`
  (`web/app.js:446-448`).

### F10. Backend layering against the AGENTS.md rules (medium)

- Rule 1 (safety) and rule 3 (sim thread only) hold in the code read. The documented exception,
  viser callbacks calling three flag-setting methods directly, is still as described
  (`transport.py:53-63`).
- Rule 2 holds by the letter (everything is inside `control/`), but the layering inside `control/`
  is loose: `NeuroLab` keeps a back-reference to the service (`service.py:129`,
  `neuro_lab.py:146`), reads a private adapter field (`neuro_lab.py:298`,
  `self.service.adapter._random`), calls service methods from below (`:709-717`) and writes forces
  to the sim directly (`:361-378`) with no check that the backend is a simulator. The driver
  reaches into it (`rugiar_driver_mjlab.py:652`, `:705`) and into `adapter._term()` (`:432`).
- `ControlService` has grown to about 60 methods across six concerns (switching, policy admin,
  training, runs, antagonist commands, lab). Ten of them are the same `getattr(self.adapter, name,
  None)` / `raise NotImplementedError` wrapper (`service.py:940-1082`): the adapter's capabilities
  are discovered by attribute probing in the service, in `status()` (`:347-378`) and again in the
  page ("key absent means unsupported").
- `METHODS` (`transport.py:64-78`) is a second list of the service's methods, kept in step by a
  test (`tests/test_control_service_methods_registered.py`). The page's method names are a third
  list with no test.
- `set_policy_stage` is called every tick from `tick()` (`service.py:1159-1160`) and mutates the
  env's command cfg: stage knowledge sits in the adapter as string tuples (`mjlab_adapter.py`
  `FAR_STAGES`, `POINT_STAGES`) that mirror the cfg file.
- Tests: `tests/test_two_sticks.py` is the only test that touches random points or order fit;
  there is no test for the status contract, for experiments' `watch` steps, or for parity with the
  trainer.

### F11. The two worktrees are joined by untracked symlinks and hardcoded paths (medium)

**Done 2026-12-16:** one repository holds the trainers and the web; the recipes run in the same clone.

Evidence: section 3, last bullet. It works on this Mac and nowhere else, and the scene-spec module
of section 6.2 has to live in code both sides import, so this needs to be made explicit first
(one branch, or one package both worktrees install).

## 6. Design

### 6.1 Loading phase

Rule: the page shows nothing as "current" that it has not received from the server, and loading a
page never changes the robot.

Boot sequence, with a visible checklist overlay on the side panel (plain HTML, already in the
static file, so it paints before any script runs):

1. Shell: tabs, panel skeletons (grey blocks at their final sizes, so nothing moves later), the
   overlay with "Connecting to the robot...". The 3D view area shows a still placeholder.
2. `GET /config` and the socket in parallel.
3. One `hello` RPC, which returns the snapshot of section 6.3: task, backend, capabilities,
   policies with their metadata, experiments, the current scene, order of magnitude 20 KB. Its
   data is prepared off the sim thread (section 6.3), so it does not wait on physics.
4. Render Operation and Training from the snapshot in one pass. The combo shows the scene the
   server says is playing; if none, it shows "No training selected".
5. Mount the viser iframe, remove the overlay when the first `tick` arrives.
6. Everything else on demand: docs iframe when the drawer opens, `training_catalog` (55 KB) when
   Create Policy opens, `system_info` and `kaggle_quota` when the Hardware drawer opens,
   `lab_weights` when the network chart is shown.

Failure is a state too: each step has a timeout and the overlay names the step that failed with a
Retry button. No `.catch(() => {})`.

What the robot does before a selection: the server starts in an **idle scene**: the active policy
runs with no order (magnitude 0, "no order = stand still", which every stage trains), no random
points, no pulses. I recommend idle rather than `paused`, because pause feeds a zero action while
the viewer keeps stepping physics (`rugiar_driver_mjlab.py:698-702`), which is a different robot
state from standing under its policy. A scene started by someone keeps running across reloads and
the page shows it as running (STOP button, combo on that training), because the scene belongs to
the server (6.2). If José prefers that a scene never outlives its viewer, add a lease, the same
idea as the lab's `LEASE_S` (`neuro_lab.py:74`): a scene started from a page stops some seconds
after the last page disconnects. That is a product decision; the default I propose is no lease,
because the MCP and scripts also start scenes.

Also in this phase: remove the automatic `request_switch` on first status
(`web/app.js:1026-1030`). If "remember the last policy per family" is wanted, the server should
remember it.

### 6.2 One scene spec

One serialisable object describes a scene. The trainer builds its env from it; the driver builds
or reconfigures its env from it; the Training combo selects one; every policy carries the one it
was trained with.

```json
{
  "schema": 1,
  "task": "Rugiar-G1Edu-Antagonist",
  "stage": "point_volume",
  "overrides": {
    "commands.targets.walk_z": [0.3, 1.0],
    "commands.targets.rel_low_z": 0.0,
    "commands.targets.order_fit": [1.34, 2.29, 1.0],
    "commands.targets.rel_order_fit": 0.7
  },
  "label": "lift: 0.3-1.0 m, no floor"
}
```

A module next to the stage definitions (for example `mjlab_tasks/scene_spec.py`) with four
functions:

- `build_env_cfg(spec, play=False)`: `STAGES[spec.stage](play)` then the overrides, applied by
  dotted path against an allow-list of fields with type checks.
- `spec_from_cli(args)`: the existing flags become shorthand that produces overrides. The rules
  that today live in `mjlab_train.py:264-306` (for example "`--point_z_min` > 0 also zeroes
  `rel_low_z`") move here and exist once.
- `resolved(spec)`: the effective values as a flat dict (episode length, order lengths, shares,
  height ranges, hand-near parameters, ball sizes, pushes, noise, reward weights) and a hash. This
  is what the web displays and what tests compare.
- `viewer_cfg(spec, fidelity)`: the play variant. `fidelity` makes the remaining differences
  explicit switches instead of side effects of `play=True`: pushes on/off, sensor noise on/off,
  time-out resets on/off. Default for the Training tab: all on, as in training.

Flow:

```
experiments/<id>/experiment.json          policies/<name>/meta.json
  "scenes": [spec, spec, ...]               "scene_spec": spec   (written by the trainer)
            \                              /
             Training combo: training -> scene ("stage default", "lift", "as trained by <policy>")
                              |
              ControlService.set_scene(spec)        mjlab_train.py --scene_spec file.json
                              |                                   |
                    build_env_cfg / viewer_cfg  <--- same module --->  build_env_cfg
```

Trainer side: `mjlab_train.py` builds its cfg only through `spec_from_cli` + `build_env_cfg`,
accepts `--scene_spec`, and writes the spec into its result file and the live-run file.
`portions.py` and `live_snapshot.py` copy it into `meta.json`. `walk_point_eval.py` takes a spec
too, so the exam is the same scene with fixed heights.

Driver side:
- `set_scene(spec)` replaces `set_random_points` + `set_order_fit` + the `watch` step lists for
  the Training tab. In scene mode the adapter stops pinning the command
  (`mjlab_adapter.py:510`) and lets `HandTargetCommand` resample by itself, with the spec's
  command cfg. `_next_random_point`, `_next_point_near_hands`, `SETTLE_FIT`, `ORDER_HOLD_S`,
  `HAND_NEAR_S`, `RANDOM_SIZES`, `OBJECT_RADIUS` and the stage tuples disappear from the adapter.
  The counters (reached, missed, d0) read the term's state instead of owning the order.
- Manual driving (sticks, fixed points, MCP `set_hand_point`) stays as a separate mode,
  `scene = manual`, labelled as such in the page: it is operation, not a training scene.
- Reward terms and episode length are fixed when the env is built. Two options: (a) relaunch the
  driver when the selected stage changes, using the mechanism that already exists for family
  switches (`rugiar_driver_mjlab.py:267`); (b) keep the env and build a second reward manager from
  the spec's reward cfg, used only for the live charts. (a) is exact and simple, and costs a
  relaunch of a few seconds per stage change; (b) avoids the relaunch but needs checking against
  mjlab's `RewardManager` and does not cover episode length or events. I recommend (a) first.
- `status.scene` = `{id, label, spec_hash, mode: idle | scene | manual | experiment, started_at,
  started_by}`. The page reads it; `L.watching` is deleted.

Page side: the Training tab shows, next to the combo, the resolved spec as a table ("episode 10 s;
orders 6-10 s; heights 0-1.0 m, 30 % on the floor; 10 % no order...") with the values that differ
from the stage default highlighted, and the fidelity switches. The Operation tab's random-points
controls either go away or become "manual scene" presets built from the same spec fields.

Existing policies have no spec. A one-off backfill from the launcher logs (`logs/point_volume/
*.log` print the `[point_volume]`, `[order_fit]`, `[hand_near]`, `[brake]` lines) can recover most
of them; the rest show "scene unknown (trained before the spec)".

### 6.3 Status: snapshot, ticks and events

| Message | When | Content | Size (estimate) |
|---|---|---|---|
| `hello` reply / `snapshot` | On connect, and on request | task, backend, capabilities, policies `[{name, created, stage, spec_hash}]`, telemetry schema (labels, notes, units), figure geometry, experiments, scene, jobs, order fit | about 20 KB, once |
| `tick` | 10 Hz | `seq`, active, pending, ramping, paused, safety_tripped, command, telemetry values only, walk target, scene progress, reward bins with `i` greater than the last one broadcast | about 3 KB |
| `event` | On change | `policies_changed`, `jobs_changed`, `scene_changed`, `experiment_changed`, each with the new slice | small, rare |

Details:
- Reward bins: the server remembers the last bin index it broadcast and sends only newer ones.
  The client already merges by index (`web/app.js:5996-5998`); if it sees a gap it calls
  `live_rewards_since(i)`. The 2 s ring stays on the server for that.
- Jobs: send `started_at` and let the page compute elapsed time; send an event when progress or
  phase changes (the external-run reader already refreshes only every 2 s).
- Build the tick dict at broadcast rate, not per control tick: the driver publishes every fifth
  tick, or the server sets a flag the sim thread checks.
- Catalogue reads (experiments, system info, families, kaggle quota, run results) move to plain
  HTTP GET endpoints or a socket-thread handler backed by a cache. They do not touch
  `ControlService` state, so rule 3 keeps its meaning; AGENTS.md should say so explicitly.
- Compatibility: keep the `status` RPC returning the merged full dict. `rugiar_mcp`,
  `agility_pilot` and `live_snapshot.py:181` use it.
- Fold `lab_poll` into the same model later: a `subscribe`/`unsubscribe` pair for the lab frames
  instead of a 100 ms timer, and one reward sampler feeding both charts.

Expected result: about 30 KB/s per client instead of 300 KB/s, and `applyStatus` work in
proportion to what changed.

### 6.4 Frontend modules without a build step

Browsers load ES modules natively: `<script type="module" src="/js/main.js">`, relative imports
with explicit `.js` extensions, no bundler, no import map needed. This keeps rule 5.

```
web/
  index.html            markup only
  css/                  base.css, operation.css, lab.css   (from the inline <style>)
  js/
    main.js             boot sequence and loading phase (6.1)
    rpc.js              socket, call(), on(event), reconnect, errors surfaced
    store.js            snapshot + tick + events merged into one state; subscribe(slice, fn)
    persist.js          the only user of localStorage; versioned keys; view preferences only
    dom.js              $, el, svgEl, escapeHtml
    operation/          policies.js, command.js, sticks.js, telemetry.js, race.js, replay.js,
                        create_policy.js, fuse.js, distill.js, hardware.js, policy_info.js
    lab/                index.js, training_picker.js, scene_table.js, strip_chart.js,
                        network.js, experiment.js, joint_can.js
    charts/             live_rewards.js, result_chart.js
```

State ownership rule: the server owns everything about the robot, the scene and the policies;
`persist.js` owns view preferences (tab, split width, panel order, chart choices); the DOM owns
nothing (inputs are rendered from the store and write through `rpc.js`).

Migration is incremental, one section per change, no behaviour change in each:
1. `lab.js` first: it is already an IIFE with five known dependencies on app.js. Make it a module;
   the implicit globals become imports as `rpc.js` and `store.js` appear. Module scripts can still
   read a classic script's top-level bindings during the transition, so the page keeps working at
   every step.
2. Extract `rpc.js` and `store.js` from app.js; app.js imports them (app.js becomes a module at
   this point; its internal globals stay internal).
3. Move sections out of app.js along its existing `// ---- section ----` markers (about 45 of
   them), most independent first: race and replay (`web/app.js:1282-2088`), hardware and Kaggle
   (`:3337-3628`), create/fuse/distill (`:3629-4894`), policy info (`:5148-5973`).

Tests that need no build: pure modules (store merge, reward-bin merge, order logic) run under
`node --test` as plain files; Node is a test runner here, not a build step. If Node is not wanted
in the repo, the same assertions can live in a `web/tests.html` page.

## 7. Migration plan

Each item is one PR-sized change with its test. Phases 0-2 are in the hands worktree; phase 3
starts in the antagonist worktree.

### Phase 0: guard rails and two small fixes

| # | Change | Test |
|---|---|---|
| 0.1 | Contract test: every method name used by `send('...')`/`call('...')` in `web/` and every `method` in `experiments/*/experiment.json` is in `transport.METHODS` | `tests/test_web_method_contract.py` (static scan) |
| 0.2 | Fix the boot race (F4): the lab waits for the connection; `loadExperiments` failures show in the page | Reproduce by hand first; then a transport test that a call made before connect is retried, once `rpc.js` exists |
| 0.3 | Docs iframe loads when the drawer first opens | Static check that `index.html` has no eager `/docs` iframe |
| 0.4 | Boot timing marks (`performance.mark`) for config, socket, first status, experiments, first lab frame, shown in the footer | None; this produces the browser numbers this review lacks |
| 0.5 | Status size budget test with a fake service of 60 policies: records today's size, becomes a limit in phase 2 | `tests/test_status_budget.py` |

### Phase 1: loading phase and server-owned scene state

| # | Change | Test |
|---|---|---|
| 1.1 | `hello` RPC returning the snapshot (built from existing pieces); boot sequence and overlay of 6.1 | `tests/test_control_transport.py`: `hello` round trip and its keys |
| 1.2 | `ControlService.scene_status()`, `start_scene(experiment_id)`, `stop_scene()`; the server runs the `watch` steps; `status.scene`; server starts idle; WATCH and the combo read it; `L.watching` removed | `tests/test_scene_state.py`: start, status, stop, restart of the page (new client sees the running scene), experiment start sets mode `experiment` |
| 1.3 | Remove the `request_switch` on first status; decide whether the server remembers the last policy | Test that connecting a client sends no command |

### Phase 2: status split

| # | Change | Test |
|---|---|---|
| 2.1 | Server: `tick` + `event` messages next to the legacy broadcast, behind a per-connection `hello` option; reward bins by cursor; telemetry schema moved to the snapshot; status built at broadcast rate | Budget test from 0.5 now asserts the tick is under 4 KB with 60 policies; cursor test in `tests/test_live_rewards.py` (no bin lost, none repeated, gap recovery) |
| 2.2 | Page: store merges snapshot, ticks and events; `lastStatusJSON` and the per-panel dedupe keys go | `node --test` on `store.js` |
| 2.3 | Catalogue reads off the sim thread (HTTP endpoints or cached handler); AGENTS.md rule 3 amended | Transport test: `experiments` answers while the sim thread is not draining |
| 2.4 | Legacy full broadcast off by default; `status` RPC kept | Existing MCP and transport tests |

### Phase 3: scene spec

| # | Change | Test |
|---|---|---|
| 3.1 | `scene_spec.py`: spec, `build_env_cfg`, `spec_from_cli`, `resolved`; `mjlab_train.py` uses it. Pure refactor | Golden test: for each flag combination used so far (stage default, portions, lift, baby, brake, order fit) the cfg equals the one the old code produced |
| 3.2 | Trainer writes the spec to its result and live-run file; `portions.py`, `live_snapshot.py` put it in `meta.json`; `--scene_spec` accepted; backfill script for existing policies | Test that a trained-and-installed policy's `meta.json` spec rebuilds an equal cfg |
| 3.3 | Driver builds its env from the active scene's stage (relaunch on stage change) | `lab_reward_terms` names equal `STAGES[stage]().rewards` keys; episode length equals the spec's |
| 3.4 | `set_scene(spec)`: the command term resamples itself in scene mode; adapter's sampler and constants removed; `set_random_points`/`set_order_fit` become thin presets over it or are retired with the MCP tools updated | Parity test: `resolved(viewer cfg) == resolved(training cfg)` apart from the declared fidelity switches; and a seeded test that the adapter does not write `time_left` or targets in scene mode |
| 3.5 | Fidelity switches (pushes, noise, time-outs) in `viewer_cfg` and the page | Test each switch changes exactly its field |
| 3.6 | `experiments/*.json`: `watch` replaced by `scenes`; Training tab shows the resolved table and "as trained by this policy" | Contract test from 0.1 extended to validate every spec in `experiments/` |
| 3.7 | `walk_point_eval.py` takes a spec | Its existing use in `portions.py` keeps its scores on one checkpoint |

Before 3.1: settle F11 (where the shared module lives and how both worktrees import it).

### Phase 4: frontend modules

One section per PR as in 6.4; each PR's test is that the page's contract test (0.1) and the
store tests pass and the section's file no longer reads a global.

### Phase 5: backend clean-ups

| # | Change | Test |
|---|---|---|
| 5.1 | RPC registry: a decorator on service methods replaces the `METHODS` set and marks read-only ones | The registration test becomes trivial; keep it |
| 5.2 | Split `ControlService` into a facade over sub-services (policies, training, commands, lab, runs); same method names on the wire | Existing tests unchanged |
| 5.3 | Adapter capabilities as declared protocols; `status()` assembled from contributors instead of `hasattr` chains | Per-adapter capability tests |
| 5.4 | `NeuroLab` takes what it needs (env accessor, scene status, reward sampler) instead of the service; no private adapter access; refuses to apply forces on a non-sim backend | `tests/test_neuro_lab.py` extended |
| 5.5 | One reward sampler for the status charts and the lab frames | `tests/test_live_rewards.py` |

## 8. Open questions for José

1. Idle at server start and scenes that survive a reload (proposed), or a lease that stops a scene
   when no page is watching?
2. Relaunching the driver when the selected stage changes (exact, a few seconds) is acceptable, or
   must stage changes be instant?
3. Should the Training tab's default show pushes and sensor noise on, as in training, or off with
   a visible switch?
4. Do the Operation tab's random-points controls stay as a manual tool, or does all scene playing
   move to the Training tab?
5. Where does the shared task and scene-spec code live: merge the antagonist task code into the
   branch the web runs from, or keep two worktrees with one installed package?

## 9. Policy lifecycle: local, then promoted (José, 2026-12-13)

Requirement, in José's words: work happens locally (the Mac, assisted by Kaggle runs); when a local
policy is the conclusion of a stage of tests and we like it, we pick it as a candidate and
**promote** it, and only promoted policies go to the GitHub repository. It must be smooth and
predictable, with no patches or special cases. Hugging Face comes later, when the platform gets
users; the design must leave room for it, but it is not built now.

Today there is no such distinction: every folder under `policies/` is the same kind of thing, live
cuts (`<run>_it<N>`) and experiments included, and what reaches git is decided by hand.

Proposed design (a phase of its own, after phase 1 here; to be settled with José before coding):

- **One field, one place.** `meta.json` gets `"tier": "local" | "promoted"` (default `local`; a
  missing field reads as `local`). Promotion records `promoted_at`, `promoted_from` (run, checkpoint)
  and the evidence the gate already writes (`gate`, curves): a promoted policy carries its exam.
- **Where the files live.** Local policies stay in a git-ignored folder; promotion copies the
  policy folder into the tracked folder in one step (`ControlService.promote_policy(name)`, the
  same single-call-surface rule as rename/delete), so git status shows exactly the promoted set.
  Kaggle results land as local policies like any other run.
- **The web.** The policy lists show the tier (a badge) and a Promote action next to Rename and
  Delete; a promoted policy cannot be deleted from the web (it is in git), only demoted by hand.
- **Later: Hugging Face.** Promotion is the hook: "publish" becomes another target of a promoted
  policy (repo today, HF model repo when users exist), never of a local one.
- **Tests.** Promote moves exactly one folder and sets the fields; a local policy is never in the
  tracked folder; the catalogue lists both tiers with the right badge.
