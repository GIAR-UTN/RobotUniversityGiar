"""Kaggle experiment: does growing agile's actor into Rugiar-G1Edu-Hands
(41 actions, Revo 2 hands) learn faster than training the same task from
scratch? Two runs side by side, one per T4, same wall-clock budget.

  GPU 0: --from_checkpoint <expanded agile actor>   (expand_policy.py)
  GPU 1: from scratch (same task, same seed, same envs)

Outputs in /kaggle/working: each run's result json, progress json (reward
terms per iteration), final checkpoint and exported ONNX.
"""
import json
import os
import subprocess
import sys
import time

BRANCH = os.environ.get("RUGIAR_BRANCH", "g1edu-hands")
MINUTES = float(os.environ.get("RUGIAR_MINUTES", "60"))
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
expanded = f"{W}/expanded_model_0.pt"
# Run from /kaggle/tmp so the repo's vendored rsl_rl/ doesn't shadow
# rsl-rl-lib (docs/mjlab_migration.md R1): the repo goes LAST on sys.path and
# we never chdir into it (with `python -c`, sys.path[0] is the live cwd).
sh(f"cd /kaggle/tmp && {sys.executable} -c \"import sys; sys.path.append('{REPO}'); "
   f"sys.argv=['x','--onnx','{REPO}/policies/unitree_g1_velocity_height_history','--out','{expanded}']; "
   f"from mjlab_tasks.velocity.expand_policy import main; main()\"", env=env)

procs = {}
# v1 (2026-12-04, 100 min): expanded walked and gripped, scratch learned to
# fall at once (6-step episodes) -- but v1 lost agile's crouch to the leg
# pose reward. v2 (pose on waist/arms only, height weight 2 / std 0.1):
#   GPU 0: continue from v1;  GPU 1: restart from the expanded agile actor.
RUNS = [("hands_v2_from_v1", f"--from_checkpoint {REPO}/policies/g1edu_hands_v1/train_checkpoint.pt"),
        ("hands_v2_expanded", f"--from_checkpoint {expanded}")]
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
