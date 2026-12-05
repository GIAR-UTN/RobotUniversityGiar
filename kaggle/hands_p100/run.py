"""Kaggle trainer for Rugiar-G1Edu-Hands (single-P100 twin of hands_expand_vs_scratch, pushed when the T4x2 queue stalls; round names use dotted micro-versions, e.g. hands_v6_1 = v6.1): one run on every GPU of the session
(torchrun, falls back to one GPU if that fails). The kernel's name is historical (its first job was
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
MINUTES = float(os.environ.get("RUGIAR_MINUTES", "150"))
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

# History (2026-12-04): v1 walked+gripped but lost the crouch; v2 crouched but
# did not advance crouched; v3 walks/turns/backs up crouched with the hands off
# the legs, but lost the sidestep; v4 got the sidestep back (sharp xy/yaw
# tracking, 20% pure sidestep); v5 added the guard posture for the hands.
# v6: ONE training line (José, 2026-12-04: parallel variants split what we
# learn) on BOTH T4s via torchrun -- rsl-rl all-reduces the gradients, each
# GPU simulates NUM_ENVS envs, so every iteration sees twice the experience.
# New terms: feet_flat and leg_joint_comfort (v4 stood on the outer edge of
# its soles with the ankle-roll joints past their stop). v6 stands flat.
# v7: a short round on top of v6 with the choreographies (José, 2026-12-04:
# sidestep, and forward/sidestep while crouched, plus the cut) -- 60% of the
# episodes play scripted cases, weighted towards lateral/crouch/cut.
NAME = os.environ.get("RUGIAR_NAME", "hands_v6_1")
BASE = os.environ.get("RUGIAR_BASE", "policies/g1edu_hands_v6/train_checkpoint.pt")
EXTRA = os.environ.get("RUGIAR_EXTRA", "--choreo 0.6 --choreo_weights lateral=3,crouch=2,cut=2")
NGPU = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 1)
start = time.time()


def launch(ngpu, minutes, tag):
    runner = (f"{sys.executable} -m torch.distributed.run --standalone --nproc_per_node={ngpu}"
              if ngpu > 1 else f"CUDA_VISIBLE_DEVICES=0 {sys.executable}")
    cmd = (f"cd {REPO} && {runner} legged_gym/scripts/mjlab_train.py "
           f"--task Rugiar-G1Edu-Hands --name {NAME} --num_envs {NUM_ENVS} --device cuda:0 "
           f"--max_minutes {minutes:.1f} --seed 1 --from_checkpoint {REPO}/{BASE} {EXTRA} "
           f"--result_path {W}/{NAME}_result.json --progress_path {W}/{NAME}_progress.json "
           f"> {W}/{NAME}_{tag}.log 2>&1")
    print("+", cmd, flush=True)
    return subprocess.Popen(cmd, shell=True, env=env)


def watch(p):
    history = []
    while p.poll() is None:
        time.sleep(30)
        try:
            with open(f"{W}/{NAME}_progress.json") as f:
                history.append(json.load(f))
        except (OSError, ValueError):
            pass
        with open(f"{W}/history.json", "w") as f:
            json.dump({NAME: history}, f)
        if history:
            print((history[-1].get("iterations_done"), history[-1].get("reward")), flush=True)
    return p.returncode


rc = watch(launch(NGPU, MINUTES, f"{NGPU}gpu"))
print("exit", rc, flush=True)
if rc != 0 and NGPU > 1:
    # Multi-GPU is untested off Kaggle: never lose the session to it. Fall
    # back to one GPU for whatever time is left.
    left = MINUTES - (time.time() - start) / 60 - 5
    if left > 20:
        print(f"multi-GPU run failed; falling back to 1 GPU for {left:.0f} min", flush=True)
        rc = watch(launch(1, left, "1gpu"))
        print("exit", rc, flush=True)
sh(f"cp -r {REPO}/logs/rsl_rl/rugiar_g1_edu_hands {W}/runs || true")
sh(f"tail -n 60 {W}/{NAME}_*.log || true")
