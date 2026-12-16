"""Kaggle trainer, Rugiar-G1Edu-Antagonist a walk stage (José, 2026-12-07). Built by build.py, see there. Every saved
model_*.pt comes out, so the Mac gates them all with the stage's eval script and keeps
the best one, not the last.
"""
import base64
import glob
import io
import tarfile
import json
import os
import subprocess
import sys
import time

COMMIT = "@COMMIT@"
OVERLAY = "@OVERLAY@"
MINUTES = @MINUTES@
STAGE = "@STAGE@"
NUM_ENVS = int(os.environ.get("RUGIAR_NUM_ENVS", "4096"))
NAME = os.environ.get("RUGIAR_NAME", STAGE)
BASE = "policies/g1edu_antagonist_walk_v0/train_checkpoint.pt"  # in the repo, unless a private dataset brings another
if @DATASET@:
    BASE, = glob.glob("/kaggle/input/**/train_checkpoint.pt", recursive=True)
EXTRA = os.environ.get("RUGIAR_EXTRA", "@EXTRA@")
TASK = "Rugiar-G1Edu-Antagonist"
W = "/kaggle/working"
REPO = "/kaggle/tmp/rugiar"


def sh(cmd, **kw):
    print("+", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, **kw)


sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh(f"git init -q {REPO} && cd {REPO} && git fetch -q --depth 1 https://github.com/GIAR-UTN/RobotUniversityGiar {COMMIT} "
   "&& git checkout -q FETCH_HEAD")
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(OVERLAY))) as t:
    t.extractall(REPO)
sh(f"{sys.executable} -m pip install -q 'mjlab==1.6.0' onnx onnxruntime pyyaml xlsxwriter")

# Exploration noise capped at 0.12 per muscle (walk_chain.py --std_max has the why).
sh(f"""{sys.executable} -c "
import torch
d = torch.load('{os.path.join(REPO, BASE)}', map_location='cpu', weights_only=False)
k = 'distribution.std_param'
d['actor_state_dict'][k] = d['actor_state_dict'][k].clamp(max=0.12)
torch.save(d, '{REPO}/base.pt')" """)

env = dict(os.environ, SIMULATOR="mjlab", PYTHONPATH="")
NGPU = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 1)
start = time.time()


def launch(ngpu, minutes, tag):
    runner = (f"{sys.executable} -m torch.distributed.run --standalone --nproc_per_node={ngpu}"
              if ngpu > 1 else f"CUDA_VISIBLE_DEVICES=0 {sys.executable}")
    cmd = (f"cd {REPO} && {runner} legged_gym/scripts/mjlab_train.py "
           f"--task {TASK} --stage {STAGE} --name {NAME} --num_envs {NUM_ENVS} --device cuda:0 "
           f"--max_minutes {minutes:.1f} --seed 11 --from_checkpoint {REPO}/base.pt {EXTRA} "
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
