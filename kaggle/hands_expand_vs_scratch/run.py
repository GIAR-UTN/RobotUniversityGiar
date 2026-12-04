"""Kaggle trainer for Rugiar-G1Edu-Hands: two runs side by side, one per T4,
same wall-clock budget. The kernel's name is historical (its first job was
expanded-agile vs from-scratch); RUNS below says what this version trains.

Outputs in /kaggle/working: each run's result json, progress json (reward
terms per iteration), final checkpoint and exported ONNX.
"""
import json
import os
import subprocess
import sys
import time

BRANCH = os.environ.get("RUGIAR_BRANCH", "g1edu-hands")
MINUTES = float(os.environ.get("RUGIAR_MINUTES", "260"))
NUM_ENVS = int(os.environ.get("RUGIAR_NUM_ENVS", "4096"))
W = "/kaggle/working"
REPO = "/kaggle/tmp/rugiar"


def sh(cmd, **kw):
    print("+", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, **kw)


sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh(f"git clone --depth 1 --branch {BRANCH} https://github.com/GIAR-UTN/RobotUniversityGiar {REPO}")
sh(f"{sys.executable} -m pip install -q 'mjlab==1.6.0' onnx onnxruntime pyyaml xlsxwriter")

env = dict(os.environ, SIMULATOR="mjlab", PYTHONPATH="")

procs = {}
# History (2026-12-04): v1 walked+gripped but lost the crouch; v2 crouched but
# did not advance crouched; v3 (100 min from v2) walks/turns/backs up
# crouched with the hands off the legs, but lost the sidestep (0.00 m/s to
# the right) and turns weaker to the right.
# v4 (both from v3): 20% pure sidestep and 10% pure turn commands (sign
# balanced, any height), height re-drawn every 2-5 s mid-stride, sharp
# xy / yaw tracking terms on top of mjlab's loose ones.
#   v5 (guard posture + sidestep, long run to use the week's quota before reset):
#   GPU 0: as committed (hand_guard_pose 1.0);  GPU 1: hand_guard_pose doubled.
V4 = f"--from_checkpoint {REPO}/policies/g1edu_hands_v4/train_checkpoint.pt"
RUNS = [("hands_v5", V4),
        ("hands_v5_guard2", V4 + " --reward_scale hand_guard_pose 2.0")]
for gpu, (name, extra) in enumerate(RUNS):
    cmd = (f"cd {REPO} && CUDA_VISIBLE_DEVICES={gpu} {sys.executable} legged_gym/scripts/mjlab_train.py "
           f"--task Rugiar-G1Edu-Hands --name {name} --num_envs {NUM_ENVS} --device cuda:0 "
           f"--max_minutes {MINUTES} --seed 1 {extra} "
           f"--result_path {W}/{name}_result.json --progress_path {W}/{name}_progress.json "
           f"> {W}/{name}.log 2>&1")
    procs[name] = subprocess.Popen(cmd, shell=True, env=env)

history = {n: [] for n in procs}
while any(p.poll() is None for p in procs.values()):
    time.sleep(30)
    for n in procs:
        try:
            with open(f"{W}/{n}_progress.json") as f:
                history[n].append(json.load(f))
        except (OSError, ValueError):
            pass
    with open(f"{W}/history.json", "w") as f:
        json.dump(history, f)
    print({n: (h[-1].get("iterations_done"), h[-1].get("reward")) if h else None for n, h in history.items()}, flush=True)

for n, p in procs.items():
    print(n, "exit", p.returncode)
sh(f"cp -r {REPO}/logs/rsl_rl/rugiar_g1_edu_hands {W}/runs || true")
sh("tail -n 40 " + " ".join(f"{W}/{n}.log" for n in procs) + " || true")
