# GIAR's real robot: Unitree G1-EDU-U8

GIAR/UTN now has a real humanoid. This doc covers what the robot is and how RUgiar
simulates it, so that every policy can be checked in sim before it touches hardware.

## The robot

Source: Big Dipper product 7921, code `G1-EDU-U8`. The spec was read from Big Dipper's API on
2026-11-17; their product page renders client-side.

| | |
|---|---|
| Total DOF | **41**: legs 6+6, waist **3**, arms 7+7 (the full 29-DOF body), plus 12 in the hands |
| Hands | Two five-finger **BrainCo Revo 2 touch** hands with tactile sensing. These are **not** Unitree Dex3-1. |
| Compute | 8-core CPU, plus an expansion board rated at 100 TOPS (Jetson Orin NX class). High- and low-level secondary development are both supported. |
| Sensors | Depth camera and 3D lidar (Livox MID-360) |
| Size / mass | 1270 × 450 × 200 mm, about 35 kg with battery |

Developer docs: <https://support.unitree.com/home/en/G1_developer/about_G1>

### From the donor's shared folder ("Humanoide", GIAR Drive, 2026-11-17)

The folder holds 3 Unitree PDFs (Remote Control, Battery and Charger, Waist Fastener) and a
links doc, which confirms:
- Camera: **Intel RealSense D435i**
  ([librealsense](https://github.com/realsenseai/librealsense),
  [realsense-ros](https://github.com/realsenseai/realsense-ros)).
- Lidar: **Livox MID-360** ([Livox-SDK2](https://github.com/Livox-SDK/Livox-SDK2),
  [livox_ros2_driver](https://github.com/Livox-SDK/livox_ros2_driver)).
- SDKs: [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2) (C++),
  [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python) (what
  `RealAdapter` targets), [unitree_ros2](https://github.com/unitreerobotics/unitree_ros2), and
  [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) for sim2sim.

**Waist fastener.** The G1-EDU ships a waist-fixing kit: two brackets and M5 screws that
lock the waist's roll and pitch. It is enabled in the Unitree Explorer app under
"waist locking". **Which mode the robot runs in decides the sim model:**
- Unlocked: 3-DOF waist. This is what `Rugiar-G1Edu-Velocity*` and Unitree's `velocity/v0`
  policy assume.
- Fastened: roll and pitch are fixed, which matches
  `g1_description/g1_29dof_lock_waist*`. Neither of our tasks covers this mode yet. It would
  need its own task, and a policy trained for it.

Check how the GIAR robot is configured before running any policy on it.

## Sim model

The body is the **29-DOF G1 with the waist unlocked**. That is exactly mjlab's own
`unitree_g1` asset, so the EDU tasks build on mjlab. In the Genesis asset tree the same body
is `resources/robots/unitree_robotics/g1_description/g1_29dof_rev_1_0.*`.

**The hands are not modeled yet.** `g1_29dof_with_hand*` is the Dex3 hand, which is the
wrong one. Locomotion ignores the hands, but their extra mass at the wrists is not
randomized yet. Do that before running anything on hardware.

The Genesis locomotion policies (`g1`, `walk_gpu_*`, `stable*`) are **12-DOF, legs only**.
They do not drive the EDU's waist or arms.

## Tasks (mjlab)

| Task | Actor obs | Use |
|---|---|---|
| `Rugiar-G1Edu-Velocity` | 96 = ang_vel 3, gravity 3, joint_pos 29, joint_vel 29, last_action 29, command 3. No `base_lin_vel`, because the real robot can't measure it. | Training our own walking policies |
| `Rugiar-G1Edu-Velocity-UnitreeObs` | 98 = unitree_rl_mjlab's contract: ang_vel, gravity, command, gait phase (0.6 s), joint_pos, joint_vel, last_action. Uses Unitree's home pose. | Running Unitree's published G1 policy, unmodified |
| `Rugiar-G1Edu-Velocity-DWAQ` | 100 = ang_vel, gravity, command, joint_pos, joint_vel, last_action, gait phase (4-dim, 0.8 s). The policy also takes a 5-frame term-major history (500) as a second ONNX input; the wrapper owns that buffer. Isaac Lab joint order, DWAQ home pose/gains, no height scan. Its PLAY default scenario is `obstacle_course` (the 10-obstacle event) on a flat base plane. | Running the DWAQ blind-stairs policy |
| `Rugiar-G1Edu-Velocity-Height` | 69 = command 4 (vx, vy, wz, height), ang_vel 3, root quat 4 (wxyz), joint_pos 29, joint_vel 29. 12 leg actions; the upper body holds zero. LEAPP home pose and PD gains. The LEAPP ONNX owns the 5-frame history and projected gravity (`LeappHistoryObsPolicy`). | Running agile's velocity-height policy with live height control; also trainable |

All four tasks are registered in `mjlab_tasks/velocity/`. The driver picks
`MjlabVelocityAdapter` (`legged_gym/control/mjlab_adapter.py`) for any task that has a
`twist` command. That adapter gives the web UI a working Command panel: manual vx/vy/yaw
(plus a height slider on `...-Height`), clamped to the trained envelope, and pinned against
mjlab's own resampling.

```bash
export SIMULATOR=genesis
rugiar train --task Rugiar-G1Edu-Velocity --name <name> --max_minutes 600
# then drive it from the control web (rugiar_driver_mjlab.py --task Rugiar-G1Edu-Velocity-UnitreeObs)
# DWAQ blind-stairs policy (defaults to --scenario obstacle_course):
#   rugiar_driver_mjlab.py --task Rugiar-G1Edu-Velocity-DWAQ
# agile velocity-height policy (height is the fourth Command-panel slider):
#   rugiar_driver_mjlab.py --task Rugiar-G1Edu-Velocity-Height
```

## Policies

| Policy | Task | Status |
|---|---|---|
| `unitree_g1_29dof_velocity_v0` | `...-UnitreeObs` | **Walks.** Unitree's own policy (unitree_rl_mjlab `velocity/v0`, Apache-2.0). 0 falls at standing, 0.5 and 1.0 m/s forward, 0.4 m/s lateral and 0.8 rad/s turning, over 15–20 s each (2026-11-17, CPU). Heading drifts at speed. |
| `unitree_g1_29dof_velocity_stairs` | `...-DWAQ` | **Walks and climbs.** DWAQ blind-stairs policy imported from GIAR's deploy_mujoco2026. 2026-11-21, CPU: 0 falls and ~4.4 m of forward progress over 5 s at 0.9 m/s on the flat base plane; a forced mjlab `moderate_stairs` patch was also climbed for 12 s with base height rising 0.79 -> 1.31 m and no fall. The policy only climbs while a forward velocity is commanded; keep vx <= 1.0 m/s. Its default arena is the project's `obstacle_course`. |
| `unitree_g1_velocity_height_history` | `...-Height` | **Walks and tracks height.** agile's `Velocity-Height-G1-History-v0` LEAPP export (`agile/data/policy/velocity_height_g1/leapp`). 2026-11-27, CPU: 0 falls and ~4.95 m forward over 10 s at 0.5 m/s; standing height responds monotonically to 0.55/0.65/0.72 m commands. The original LEAPP bundle is kept as `leapp.yaml` next to `deploy.yaml`. Height is the fourth slider in the Command panel. |
| `g1edu_walk_smoke` | `Rugiar-G1Edu-Velocity` | Pipeline smoke only: 230 iterations, 10 min of CPU, 64 envs. It stands but does not walk yet. A real run needs hours. |

Other external candidates, best first (the survey was done 2026-11-17):
- GR00T-WholeBodyControl Walk/Balance: 15-DOF lower body, 516-value observation.
- FALCON / ASAP `g1_29dof`: HumanoidVerse joint order.
- NVIDIA GEAR-SONIC: whole-body tracking. The heaviest of these stacks.

Each one needs its own observation-contract task, built the same way as the UnitreeObs
and DWAQ variants.

## On the real robot (first bring-up, 2026-12-01)

Both imported 29-DOF policies have run on GIAR's G1, on a harness, from the robot's own
Jetson (`192.168.123.164`, Ubuntu 20.04, Python 3.8). This is a standalone bring-up tool
in `deploy_real/`, not the `ControlService` stack yet: it talks DDS directly.

| Policy | Runner | Result |
|---|---|---|
| `unitree_g1_29dof_velocity_stairs` (DWAQ) | `deploy_real/g1_dwaq_real.py` | 45 s walking with the remote's sticks (vx/vy ±0.3 m/s, yaw ±0.8 rad/s, ~100° turned). Mean tilt 2.0°, versus 5.7° for a plain PD hold of the same pose. Knee torque stayed low (median ~7 Nm), so the harness carried part of the weight. |
| `unitree_g1_velocity_height_history` (PR #30) | `deploy_real/g1_height_real.py`, same runner | Stood and crouched from the right stick. Needs `onnxruntime >= 1.17` (IR v10). |

Network and setup:
- A wired PC is `192.168.123.222/24`. The robot shows up as `.161` (loco board), `.164` (Jetson) and `.120` (lidar).
- On the Jetson, copy `deploy_real/` and `policies/<name>/` to `~/rugiar`. Create a venv with `--system-site-packages` (it reuses the system `unitree_sdk2py`) and install `onnxruntime==1.19.2` in it.
- A low battery shows up as **no `rt/lowstate` at all** and abrupt Jetson reboots. After a fresh boot, `lowstate` takes about 20 s to appear.

The runner has three modes:

```bash
python -m deploy_real.g1_dwaq_real                      # shadow: reads the robot, runs the ONNX, publishes nothing
python -m deploy_real.g1_dwaq_real --remote-test        # read-only: echoes the remote's buttons and sticks
python -m deploy_real.g1_dwaq_real --active --release --joystick \
    [--policy-dir ~/rugiar/policies/unitree_g1_velocity_height_history]
```

The `--active` sequence is gated by the remote:

| Phase | What happens |
|---|---|
| WAIT | Publishes nothing. |
| START | 3 s ramp to the policy's default pose. |
| HOLD | Holds that pose. |
| A | Runs the policy. |

Any of the following latches DAMPING (kp=0, kd=8) until the program exits:
- SELECT or L2+B on the remote;
- tilt above 40°;
- a NaN in the state or the policy output;
- `lowstate` older than 0.1 s;
- Ctrl+C, SIGTERM or SIGHUP.

Sticks: the left stick walks and the right stick turns. On the height policy, pulling the right stick down crouches, from 0.72 m down to 0.40 m.

Each active run saves a `.npz` log with the phase, the measured state, the command, the joint targets and each motor's estimated torque.

Remote L2+R2 did **not** release Unitree's `ai` motion service on this robot, so use `--release`. At the end of a session, restore the service with `MotionSwitcherClient().SelectMode("ai")`, or reboot the robot.

## Before hardware

1. Randomize the mass of the Revo 2 hands, or model them.
2. Finish `RealAdapter` with `unitree_sdk2py` (see its `NotImplementedError` notes; AGENTS.md
   rule 6 no longer blocks this, since the hardware exists).
3. Sim2sim against Unitree's own MuJoCo deploy (`unitree_rl_mjlab/deploy`) with the same
   ONNX, so that our observation builder can be compared with theirs value by value.
