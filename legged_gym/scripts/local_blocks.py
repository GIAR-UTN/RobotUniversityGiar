"""Chain short local training blocks (v6.1, v6.2, ...) while the cloud queues.

José (2026-12-05): a Kaggle round once waited 3.5 h, another 9+ h, in the
queue. Instead of idling, the Mac trains in 10-minute blocks, each one
continuing the last (same task, same choreography mix, Adam state carried
over), and the chain head is pushed so the next cloud round starts from it.

Each block:
  1. trains with mjlab_train.py --native_physics (native MuJoCo on the CPU
     cores, ~11x mujoco_warp's CPU backend, same rewards/obs/DR) and the
     policy on the Apple GPU (--policy_device mps);
  2. is gated twice: on the validation choreographies (choreo_eval.py,
     native engine) against the current head -- a new fall, or more than
     MAX_WORSE cases flagged worse, rejects it -- and on the skills table
     (hands_skills_eval.py) against a fixed anchor policy -- a fall, a
     commanded axis tracked more than SKILL_TOL worse, or peak torque more
     than TORQUE_TOL above the anchor, rejects it. A rejected block is retried
     from the last accepted one with another seed;
  3. if accepted, becomes policies/g1edu_hands_v<major>_<k>/ (checkpoint.onnx,
     train_checkpoint.pt, meta.json -- what the viewer's Refresh picks up) and
     the chain head: policies/g1edu_hands_chain/ + kaggle/chain_base.txt.
  4. with --push, the chain head is committed and pushed at most every
     --push_every_min minutes (each checkpoint is ~11 MB with its Adam state;
     pushing every block would bloat the repo).

On Kaggle, mjlab_train.py replaces the kernel's default base checkpoint by
kaggle/chain_base.txt when that file exists, so a kernel that was queued
before the chain advanced still starts from its head (it clones the branch
when it starts).

usage:
  python legged_gym/scripts/local_blocks.py [--blocks 0] [--minutes 10] \\
      [--num_envs 512] [--push] [--extra "--choreo 0.6 ..."]
  --blocks 0 = run until a file named STOP appears in the chain folder.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
CHAIN = REPO / "policies" / "g1edu_hands_chain"
CHAIN_BASE_TXT = REPO / "kaggle" / "chain_base.txt"
TASK = "Rugiar-G1Edu-Hands"
# turn=2 (2026-12-05): every fine-tune so far lost turn tracking first.
DEFAULT_EXTRA = "--choreo 0.6 --choreo_weights lateral=3,crouch=2,cut=2,turn=2 --native_threads 5"


def sh(cmd, **kw):
  print("+", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush=True)
  return subprocess.run(cmd, cwd=REPO, **kw)


def env():
  return dict(os.environ, SIMULATOR="mjlab", PYTHONPATH="")


def load_state():
  f = CHAIN / "chain.json"
  if f.exists():
    return json.loads(f.read_text())
  return {
    "base_name": "g1edu_hands_v6", "major": 6, "minor": 0,
    "head": "policies/g1edu_hands_v6/train_checkpoint.pt",
    "head_onnx": "policies/g1edu_hands_v6/checkpoint.onnx",
    "head_name": "g1edu_hands_v6", "blocks": [], "seed": 100,
    "anchor_onnx": "policies/g1edu_hands_v6/checkpoint.onnx",
  }


def save_state(st):
  CHAIN.mkdir(parents=True, exist_ok=True)
  (CHAIN / "chain.json").write_text(json.dumps(st, indent=1))


MAX_WORSE = 3
# Skills gate vs a FIXED anchor (2026-12-05): a head-relative gate lets small
# per-block losses add up -- the chain drifted from v6.8 (turn 1.0 rad/s ->
# +0.85/-0.90 measured) to v6.11 (+0.64/-0.69) with every block passing, and
# the Kaggle v7 round dropped the left turn to 0.41. The anchor only moves
# when José promotes a policy (chain.json "anchor_onnx").
SKILL_TOL = 0.10   # m/s or rad/s of extra tracking error on a commanded axis
TORQUE_TOL = 0.15  # extra peak torque, share of the motor limit


def skills(onnxs, out_json):
  r = sh([PY, "legged_gym/scripts/hands_skills_eval.py", "--json", str(out_json)] + [str(o) for o in onnxs],
         env=env(), capture_output=True, text=True)
  if r.returncode != 0 or not Path(out_json).exists():
    raise RuntimeError("skills eval failed: " + (r.stdout + r.stderr)[-400:])
  return json.loads(Path(out_json).read_text())


def skills_gate(st, onnx, work):
  anchor = REPO / st["anchor_onnx"]
  cache = work / f"skills_anchor_{st['anchor_onnx'].replace('/', '_')}.json"
  if not cache.exists():
    skills([anchor], cache)
  a_rows = list(json.loads(cache.read_text()).values())[0]
  try:
    c_rows = list(skills([onnx], work / f"{Path(onnx).parent.name}_skills.json").values())[0]
  except RuntimeError as e:
    return False, str(e), []
  bad = []
  for a, c in zip(a_rows, c_rows):
    if c["fell"] and not a["fell"]:
      bad.append(f"{c['name']}: fell")
      continue
    for ax in ("vx", "vy", "wz"):
      if abs(c["cmd"][ax]) < 1e-6:
        continue
      ea, ec = abs(a[ax] - c["cmd"][ax]), abs(c[ax] - c["cmd"][ax])
      if ec > ea + SKILL_TOL:
        bad.append(f"{c['name']}: {ax} {a[ax]:+.2f}->{c[ax]:+.2f}")
    if c["torque"] > a["torque"] + TORQUE_TOL:
      bad.append(f"{c['name']}: torque {a['torque']*100:.0f}->{c['torque']*100:.0f}%")
  name = Path(st["anchor_onnx"]).parent.name
  return (not bad), ("ok" if not bad else f"skills worse than anchor {name}: " + "; ".join(bad)), bad


def gate(st, onnx, out_json):
  # Against the current head, not the chain's base: v6.2-v6.5 passed a
  # falls-only gate vs v6 while 4-7 of 9 validation cases got worse (yaw
  # tracking +0.02-0.05 rad/s, two turn transitions 0.7 -> 1.4 s), even as
  # height tracking improved 2-3x. Each block may now cost at most MAX_WORSE
  # flagged cases vs the block before it.
  base_onnx = REPO / st["head_onnx"]
  r = sh([PY, "legged_gym/scripts/choreo_eval.py", "--reps", "2", "--workers", "2",
          "--threads", "4", "--json", str(out_json),
          f"base={base_onnx}", f"cand={onnx}"], env=env(), capture_output=True, text=True)
  text = r.stdout + r.stderr
  if r.returncode != 0:
    return False, "eval failed: " + text[-400:], []
  falls, worse = [], []
  case = None
  for line in text.splitlines():
    if line and not line.startswith(" ") and "[" in line:
      case = line.split()[0]
    s = line.strip()
    if s.startswith("base") and "FELL" in s:
      falls.append((case, "base"))
    if s.startswith("cand") and "FELL" in s:
      falls.append((case, "cand"))
    if s.startswith("cand vs base"):
      worse = s.split("worse:", 1)[1].strip().split(", ") if "worse:" in s else []
  base_fell = {c for c, who in falls if who == "base"}
  new_falls = sorted({c for c, who in falls if who == "cand"} - base_fell)
  if new_falls:
    return False, f"new falls in {', '.join(new_falls)}", worse
  if len(worse) > MAX_WORSE:
    return False, f"{len(worse)} cases worse than {st['head_name']}", worse
  return True, "ok", worse


def free_pct():
  """macOS memory_pressure's free percentage (100 if unavailable)."""
  try:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=30).stdout
    for line in out.splitlines():
      if "free percentage" in line:
        return int(line.rsplit(":", 1)[1].strip().rstrip("%"))
  except Exception:
    pass
  return 100


def wait_for_memory(args):
  while (f := free_pct()) < args.min_free_pct:
    print(f"[chain] memory free {f}% < {args.min_free_pct}%, waiting", flush=True)
    time.sleep(60)


def attach_log(policy_dir, log):
  """Bake the block's reward curves into its meta.json (web policy info)."""
  try:
    os.environ.setdefault("SIMULATOR", "mjlab")
    if str(REPO) not in sys.path:
      sys.path.append(str(REPO))  # appended: site-packages' rsl_rl must win
    from legged_gym.control.training import attach_training_log
    attach_training_log(policy_dir, log)
  except Exception as e:  # curves are a nicety; never fail a block over them
    print(f"[chain] could not attach {log} to {policy_dir}: {e}", flush=True)


def run_block(st, args):
  k = st["minor"] + 1
  name = f"hands_v{st['major']}_{k}"
  work = REPO / "logs" / "local_chain"  # logs/ is gitignored
  work.mkdir(parents=True, exist_ok=True)
  res = work / f"{name}_result.json"
  prog = work / f"{name}_progress.json"
  log = work / f"{name}.log"
  st["seed"] += 1
  cmd = [PY, "legged_gym/scripts/mjlab_train.py", "--task", TASK, "--name", name,
         "--num_envs", str(args.num_envs), "--device", "cpu", "--native_physics",
         "--policy_device", args.policy_device, "--max_minutes", str(args.minutes),
         "--seed", str(st["seed"]), "--from_checkpoint", str(REPO / st["head"]),
         "--result_path", str(res), "--progress_path", str(prog)] + args.extra.split()
  t0 = time.time()
  # 2026-12-05: 1024 envs ran the 16 GB Mac out of memory (macOS "out of
  # application memory" with other apps open). 512 envs / 5 threads peak at
  # ~3.3 GB; a watchdog also kills the block if free memory drops too low.
  print("+", " ".join(map(str, cmd)), flush=True)
  with open(log, "w") as f:
    p = subprocess.Popen(cmd, cwd=REPO, env=env(), stdout=f, stderr=subprocess.STDOUT)
    while p.poll() is None:
      time.sleep(15)
      if free_pct() < args.kill_free_pct:
        p.kill()
        p.wait()
        return None, f"killed: memory free below {args.kill_free_pct}%"
    rc = p.returncode
  if rc != 0 or not res.exists():
    return None, f"training failed (rc {rc}), see {log}"
  r = json.loads(res.read_text())
  p = json.loads(prog.read_text()) if prog.exists() else {}
  ok, why, worse = gate(st, r["policy_path"], work / f"{name}_choreo.json")
  skill_bad = []
  if ok:
    ok, why, skill_bad = skills_gate(st, r["policy_path"], work)
  info = {
    "version": f"{st['major']}.{k}", "name": name, "accepted": ok, "why": why,
    "worse_cases": worse, "skills_worse": skill_bad, "iterations": r["iterations_done"],
    "reward": p.get("reward"), "episode_length": p.get("episode_length"),
    "minutes": round((time.time() - t0) / 60, 1), "from": st["head_name"],
  }
  if not ok:
    return info, why
  pname = f"g1edu_hands_v{st['major']}_{k}"
  dst = REPO / "policies" / pname
  dst.mkdir(parents=True, exist_ok=True)
  shutil.copy(r["policy_path"], dst / "checkpoint.onnx")
  shutil.copy(r["train_checkpoint_path"], dst / "train_checkpoint.pt")
  meta = {
    "task": TASK, "created_at": time.time(), "simulator": "mjlab",
    "category": "g1edu-mjlab-velocity", "base_policy": st["head_name"],
    "iterations_done": r["iterations_done"], "reward_scales": {},
    "trained_via": (f"local block v{info['version']} (local_blocks.py: native MuJoCo physics on "
                    f"the CPU, policy on {args.policy_device}, {args.num_envs} envs, "
                    f"{args.minutes:g} min, Adam resumed)"),
    "note": (f"Chain block v{info['version']} on top of {st['head_name']}. Gate: no new falls "
             f"and at most {MAX_WORSE} cases worse vs {st['head_name']}, skills table within "
             f"{SKILL_TOL} of anchor {Path(st['anchor_onnx']).parent.name}; cases flagged worse: "
             f"{', '.join(worse) or 'none'}. Training reward {info['reward']}, episode length "
             f"{info['episode_length']}. Sim only."),
  }
  (dst / "meta.json").write_text(json.dumps(meta, indent=1))
  attach_log(dst, log)  # reward curves for the web's policy info
  # chain head
  CHAIN.mkdir(parents=True, exist_ok=True)
  for fn in ("checkpoint.onnx", "train_checkpoint.pt", "meta.json"):
    shutil.copy(dst / fn, CHAIN / fn)
  st.update(minor=k, head=str((dst / "train_checkpoint.pt").relative_to(REPO)),
            head_onnx=str((dst / "checkpoint.onnx").relative_to(REPO)), head_name=pname)
  CHAIN_BASE_TXT.write_text("policies/g1edu_hands_chain/train_checkpoint.pt\n")
  return info, "accepted"


def push(st):
  files = ["policies/g1edu_hands_chain", "kaggle/chain_base.txt"]
  sh(["git", "add", "-f"] + files)
  msg = (f"Local chain head v{st['major']}.{st['minor']} ({st['head_name']})\n\n"
         f"Blocks so far: {len(st['blocks'])}, accepted "
         f"{sum(b['accepted'] for b in st['blocks'])}. See policies/g1edu_hands_chain/chain.json.\n\n"
         "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
         "Claude-Session: https://claude.ai/code/session_01BVfhP3WPXKyjVwaaQSSVt8")
  if sh(["git", "commit", "-q", "-m", msg, "--"] + files).returncode == 0:
    sh(["git", "push", "-q", "giar", "HEAD"])


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--blocks", type=int, default=0, help="number of blocks (0 = until STOP file)")
  ap.add_argument("--minutes", type=float, default=10)
  ap.add_argument("--num_envs", type=int, default=512)
  ap.add_argument("--min_free_pct", type=int, default=25, help="wait before a block until this much memory is free")
  ap.add_argument("--kill_free_pct", type=int, default=15, help="kill a running block below this")
  ap.add_argument("--policy_device", default="mps")
  ap.add_argument("--extra", default=DEFAULT_EXTRA, help="extra mjlab_train.py flags (same as the cloud round)")
  ap.add_argument("--push", action="store_true")
  ap.add_argument("--push_every_min", type=float, default=30)
  args = ap.parse_args()

  st = load_state()
  st.setdefault("anchor_onnx", st["head_onnx"])
  save_state(st)
  last_push = 0.0
  n = 0
  while args.blocks == 0 or n < args.blocks:
    if (CHAIN / "STOP").exists():
      print("STOP file found, ending the chain", flush=True)
      break
    wait_for_memory(args)
    info, why = run_block(st, args)
    n += 1
    if info:
      st["blocks"].append(info)
    save_state(st)
    print(f"[chain] block {n}: {why}; head = {st['head_name']}", flush=True)
    if args.push and info and info["accepted"] and time.time() - last_push >= args.push_every_min * 60:
      push(st)
      last_push = time.time()
  if args.push and st["blocks"] and time.time() - last_push > 0 and last_push == 0.0:
    push(st)


if __name__ == "__main__":
  main()
