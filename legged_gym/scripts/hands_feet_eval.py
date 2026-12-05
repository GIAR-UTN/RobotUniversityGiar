"""usage: SIMULATOR=mjlab python legged_gym/scripts/hands_feet_eval.py a.onnx b.onnx ...
          (--geoms lists the sole collision capsules)

Are the feet flat? For each policy and a few commands, measures per foot:
sole tilt (angle between foot z and world z, plus pitch/roll), and where the
ground contacts sit along the sole (heel-only / toe-only / full)."""
import os, sys; R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); sys.path.append(R)
import numpy as np, torch, onnxruntime as ort, mujoco
import mjlab_tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from legged_gym.control.mjlab_adapter import adapter_for_env
SK=[("parado quieto",0,0,0,.72),("agachado quieto",0,0,0,.45),("adelante 0.5",.5,0,0,.72),("derecha 0.4",0,-.4,0,.72)]
cfg=load_env_cfg("Rugiar-G1Edu-Hands", play=True); cfg.scene.num_envs=1
env=ManagerBasedRlEnv(cfg=cfg, device="cpu"); ad=adapter_for_env(env)
m=env.sim.mj_model; d=mujoco.MjData(m)
bid=lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot/"+n)
FOOT={s:bid(f"{s}_ankle_roll_link") for s in ("left","right")}
FG={s:[g for g in range(m.ngeom) if m.geom_bodyid[g]==b and (m.geom_contype[g]|m.geom_conaffinity[g])] for s,b in FOOT.items()}
if "--geoms" in sys.argv:
    for s,gs in FG.items():
        for g in gs: print(s, m.geom(g).name, m.geom_type[g], np.round(m.geom_pos[g],3), np.round(m.geom_size[g],3))
    sys.exit()
def qpos():
    q=env.sim.data.qpos[0]; return q.cpu().numpy() if hasattr(q,"cpu") else np.asarray(q)
for onnx in sys.argv[1:]:
    sess=ort.InferenceSession(onnx); iname=sess.get_inputs()[0].name
    act=lambda o: torch.as_tensor(sess.run(None,{iname:o["actor"].numpy().astype(np.float32)})[0])
    print(f"\n=== {onnx.split('/')[-2]}")
    print(f"{'comando':16s} {'pie':5s} {'incl°':>6s} {'pitch°':>7s} {'roll°':>6s} {'apoyo: talón/punta/plano/aire %':>34s}")
    for name,vx,vy,wz,h in SK:
        obs,_=env.reset(); ad.set_command(0,0,0,height=.72,grip=[0,0])
        for _ in range(50): obs,*_=env.step(act(obs)); ad.before_step()
        ad.set_command(vx,vy,wz,height=h,grip=[0,0])
        st={s:[] for s in FOOT}
        for i in range(250):
            obs,*_=env.step(act(obs)); ad.before_step()
            if i<100: continue
            d.qpos[:]=qpos(); mujoco.mj_forward(m,d)
            for s,b in FOOT.items():
                Rf=d.xmat[b].reshape(3,3); z=Rf[:,2]
                pitch=np.degrees(np.arcsin(np.clip(-Rf[2,0],-1,1)))   # toe up = +
                roll=np.degrees(np.arctan2(Rf[2,1],Rf[2,2]))
                tilt=np.degrees(np.arccos(np.clip(z[2],-1,1)))
                xs=[]
                for c in d.contact[:d.ncon]:
                    if c.geom1 in FG[s] or c.geom2 in FG[s]:
                        xs.append((Rf.T@(c.pos-d.xpos[b]))[0])
                kind="aire" if not xs else ("plano" if max(xs)-min(xs)>0.10 else ("talón" if np.mean(xs)<0.039 else "punta"))
                st[s].append((tilt,pitch,roll,kind))
        for s in FOOT:
            a=np.array([x[:3] for x in st[s]]); k=[x[3] for x in st[s]]
            pct="/".join(f"{100*k.count(t)/len(k):3.0f}" for t in ("talón","punta","plano","aire"))
            print(f"{name:16s} {s:5s} {a[:,0].mean():6.1f} {a[:,1].mean():+7.1f} {a[:,2].mean():+6.1f} {pct:>34s}")
env.close()
