"""Kaggle trainer for Rugiar-G1Edu-Antagonist, stage stand: the push round (José,
2026-12-06: "una postura más estable ... empujones más fuertes laterales y
de todas las direcciones, 1 hora en kaggle").

One run on every GPU of the session (torchrun; falls back to one GPU if
that fails), fine-tuning the stand chain head with the task's strong
all-direction pushes (mdp.push_all_directions, ramped from 30 % over the
first ~1000 iterations). Every saved model_*.pt is copied out, so the Mac
can gate them all with stand_eval.py and keep the best one, not the last.

Outputs in /kaggle/working: result json, progress json, history.json,
the run folder (all checkpoints) and the logs.
"""
import json
import os
import subprocess
import sys
import time

BRANCH = os.environ.get("RUGIAR_BRANCH", "g1edu-antagonist")
MINUTES = float(os.environ.get("RUGIAR_MINUTES", "60"))
NUM_ENVS = int(os.environ.get("RUGIAR_NUM_ENVS", "4096"))
NAME = os.environ.get("RUGIAR_NAME", "stand_push")
BASE = os.environ.get("RUGIAR_BASE", "policies/g1edu_antagonist_stand_v3/train_checkpoint.pt")
EXTRA = os.environ.get("RUGIAR_EXTRA", "--learning_rate 0.0001")
TASK = "Rugiar-G1Edu-Antagonist"
W = "/kaggle/working"
REPO = "/kaggle/tmp/rugiar"


def sh(cmd, **kw):
    print("+", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, **kw)


sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh(f"git clone --depth 1 --branch {BRANCH} https://github.com/GIAR-UTN/RobotUniversityGiar {REPO}")
sh(f"{sys.executable} -m pip install -q 'mjlab==1.6.0' onnx onnxruntime pyyaml xlsxwriter")

env = dict(os.environ, SIMULATOR="mjlab", PYTHONPATH="")
NGPU = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 1)
start = time.time()


def launch(ngpu, minutes, tag):
    runner = (f"{sys.executable} -m torch.distributed.run --standalone --nproc_per_node={ngpu}"
              if ngpu > 1 else f"CUDA_VISIBLE_DEVICES=0 {sys.executable}")
    cmd = (f"cd {REPO} && {runner} legged_gym/scripts/mjlab_train.py "
           f"--task {TASK} --stage stand --name {NAME} --num_envs {NUM_ENVS} --device cuda:0 "
           f"--max_minutes {minutes:.1f} --seed 7 --from_checkpoint {REPO}/{BASE} {EXTRA} "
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
    left = MINUTES - (time.time() - start) / 60 - 5
    if left > 15:
        print(f"multi-GPU run failed; falling back to 1 GPU for {left:.0f} min", flush=True)
        rc = watch(launch(1, left, "1gpu"))
        print("exit", rc, flush=True)
sh(f"cp -r {REPO}/logs/rsl_rl/rugiar_g1_edu_antagonist {W}/runs || true")
sh(f"tail -n 60 {W}/{NAME}_*.log || true")
