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
MINUTES = float(os.environ.get("RUGIAR_MINUTES", "100"))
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
# v1 (2026-12-04, 100 min): expanded agile walked and gripped (scratch learned
# to fall), but lost the crouch to the leg pose reward. v2 (60 min, pose on
# waist/arms only): crouches and walks, grip weak, does NOT advance crouched.
# v3 (both from v2): half the commands crouched with their own vx/vy/wz,
# mjlab's velocity curriculum removed, hand-leg clearance + contact
# penalties, one-sided "don't rise above the commanded height" penalty.
#   GPU 0: task weights as committed;  GPU 1: velocity tracking weight 3.
V2 = f"--from_checkpoint {REPO}/policies/g1edu_hands_v2/train_checkpoint.pt"
RUNS = [("hands_v3", V2),
        ("hands_v3_vel3", V2 + " --reward_scale track_linear_velocity 3.0")]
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
