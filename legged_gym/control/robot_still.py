"""A fixed still of the robot the driver runs, for the neuro lab's policy card.

The live sim's MuJoCo model is saved as a binary .mjb with env 0's pose, and a
SEPARATE process renders it offscreen. Rendering never runs inside the driver
process: an OpenGL context created on the sim thread can take the whole server
down, and the still is not worth that risk. The PNG is cached per task under
logs/lab_cache/.

Run as a script (no legged_gym import): python legged_gym/control/robot_still.py MODEL.mjb QPOS.npy OUT.png
"""
from __future__ import annotations

import base64
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE = REPO_ROOT / "logs" / "lab_cache"
_JOBS: dict = {}


def robot_still(service) -> dict | None:
    task = service.task_name or "robot"
    out = CACHE / f"{task}.png"
    job = _JOBS.get(task)
    if job is not None and not out.is_file():
        if job.poll() is None:
            return {"available": False, "pending": True, "reason": "rendering the still…"}
        _JOBS.pop(task, None)
        if not out.is_file():
            return {"available": False, "reason": (job.stdout.read() if job.stdout else "render failed")[-400:]}
    if not out.is_file():
        env = getattr(service.adapter, "env", None)
        if env is None:
            return {"available": False, "reason": "no simulator in this driver"}
        try:
            import mujoco
            import numpy as np
            CACHE.mkdir(parents=True, exist_ok=True)
            model = env.sim.mj_model
            mjb = CACHE / f"{task}.mjb"
            mujoco.mj_saveModel(model, str(mjb), None)
            qpos = env.sim.data.qpos[0].detach().cpu().numpy() if hasattr(env.sim.data.qpos, "detach") \
                else np.asarray(env.sim.data.qpos)[0]
            npy = CACHE / f"{task}.qpos.npy"
            np.save(npy, qpos)
            _JOBS[task] = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), str(mjb), str(npy), str(out)],
                cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except Exception as e:  # noqa: BLE001
            return {"available": False, "reason": f"{type(e).__name__}: {e}"}
        return {"available": False, "pending": True, "reason": "rendering the still…"}
    return {"available": True, "task": task, "png": base64.b64encode(out.read_bytes()).decode()}


def _render(mjb: str, qpos_path: str, out: str, size: int = 520) -> None:
    import mujoco
    import numpy as np
    model = mujoco.MjModel.from_binary_path(mjb)
    data = mujoco.MjData(model)
    # A fixed portrait: the model's home keyframe when it has one (else the live pose's joints),
    # standing at the origin, facing +x, seen from the front three-quarter.
    if model.nkey > 0:
        data.qpos[:] = model.key_qpos[0]
    else:
        qpos = np.load(qpos_path)
        n = min(model.nq, qpos.size)
        data.qpos[:n] = qpos[:n]
    if model.nq >= 7:
        data.qpos[0:2] = 0.0
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        if data.qpos[2] < 0.3:
            data.qpos[2] = 0.79
    mujoco.mj_forward(model, data)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, size)
    model.vis.global_.offheight = max(model.vis.global_.offheight, size)
    renderer = mujoco.Renderer(model, size, size)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    root_z = float(data.qpos[2]) if model.nq >= 7 else 0.8
    cam.lookat[:] = [0.0, 0.0, max(0.5, root_z - 0.05)]
    cam.distance = 2.4
    cam.azimuth = 200.0
    cam.elevation = -10.0
    opt = mujoco.MjvOption()
    renderer.update_scene(data, camera=cam, scene_option=opt)
    img = renderer.render()
    from PIL import Image
    Image.fromarray(img).save(out)


if __name__ == "__main__":
    _render(sys.argv[1], sys.argv[2], sys.argv[3])
