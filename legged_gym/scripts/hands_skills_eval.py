"""Regression table for Rugiar-G1Edu-Hands: 15 skills (stand, walk, back up,
sidestep, turn, the same crouched, grip), one row each, per policy. Reports
the measured vx / vy / wz, height, hand closure and peak torque (% of the
motor limit). Run before installing a policy, next to curve_watch.py and
choreo_eval.py (José, 2026-12-04: no skill may be lost silently).

usage: SIMULATOR=mjlab python legged_gym/scripts/hands_skills_eval.py [--json out.json] a.onnx b.onnx ...
  --json writes, per policy, each skill's command and measurement (local_blocks.py
  gates chain blocks on it).
"""
import os, sys; R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); sys.path.append(R)
import json
import numpy as np, torch, onnxruntime as ort
JSON_OUT=None
if "--json" in sys.argv:
    k=sys.argv.index("--json"); JSON_OUT=sys.argv[k+1]; del sys.argv[k:k+2]
import mjlab_tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from legged_gym.control.mjlab_adapter import adapter_for_env
from mjlab_tasks.velocity import mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab_tasks.assets.g1_revo2 import ACTUATED_HAND_JOINTS
SK=[("parado",0,0,0,.72,0,0),("adelante 0.5",.5,0,0,.72,0,0),("adelante 1.0",1.0,0,0,.72,0,0),("atrás 0.5",-.5,0,0,.72,0,0),
    ("izquierda 0.4",0,.4,0,.72,0,0),("derecha 0.4",0,-.4,0,.72,0,0),("gira izq 1.0",0,0,1.0,.72,0,0),("gira der 1.0",0,0,-1.0,.72,0,0),
    ("agach. adelante 0.8",.8,0,0,.45,0,0),("agach. atrás 0.5",-.5,0,0,.45,0,0),("agach. izquierda 0.3",0,.3,0,.45,0,0),
    ("agach. derecha 0.3",0,-.3,0,.45,0,0),("agach. gira 0.8",0,0,.8,.45,0,0),("agach. cierra izq",.4,0,0,.45,1,0),("parado cierra ambas",0,0,0,.72,1,1)]
cfg=load_env_cfg("Rugiar-G1Edu-Hands", play=True); cfg.scene.num_envs=1
env=ManagerBasedRlEnv(cfg=cfg, device="cpu"); ad=adapter_for_env(env)
hc=SceneEntityCfg("robot", joint_names=ACTUATED_HAND_JOINTS, preserve_order=True); hc.resolve(env.scene)
rob=env.scene["robot"]; hi=env.sim.mj_model.actuator_forcerange[rob.indexing.ctrl_ids.cpu().numpy(),1]
res={}
for onnx in sys.argv[1:]:
    sess=ort.InferenceSession(onnx); iname=sess.get_inputs()[0].name; rows=[]
    for name,vx,vy,wz,h,gl,gr in SK:
        obs,_=env.reset(); ad.set_command(0,0,0,height=.72,grip=[0,0])
        for _ in range(50):
            obs,*_=env.step(torch.as_tensor(sess.run(None,{iname:obs["actor"].numpy().astype(np.float32)})[0])); ad.before_step()
        ad.set_command(vx,vy,wz,height=h,grip=[gl,gr]); m=[];fell=False
        for i in range(250):
            obs,_,term,_,_=env.step(torch.as_tensor(sess.run(None,{iname:obs["actor"].numpy().astype(np.float32)})[0])); ad.before_step()
            if term.any(): fell=True; break
            if i>=100:
                v=rob.data.root_link_lin_vel_b[0]; w=rob.data.root_link_ang_vel_b[0,2]
                m.append([float(v[0]),float(v[1]),float(w),float(rob.data.root_link_pos_w[0,2]),*mdp.hand_closure(env,hc)[0].tolist(),float((rob.data.actuator_force[0].abs().numpy()/hi).max())])
        a=np.array(m) if m else np.full((1,7),np.nan)
        rows.append((name,fell,a[:,0].mean(),a[:,1].mean(),a[:,2].mean(),a[:,3].mean(),a[:,4].mean(),a[:,5].mean(),a[:,6].max()))
    res[onnx]=rows
names=[o.split('/')[-3] if 'runs' in o else o.split('/')[-2] for o in sys.argv[1:]]
print(f"{'habilidad':22s}"+"".join(f" | {n[:28]:^40s}" for n in names))
print(f"{'':22s}"+" | vx    vy    wz    z    cierre L/R  torq"*len(names))
for k,(name,*_) in enumerate(SK):
    line=f"{name:22s}"
    for o in sys.argv[1:]:
        _,fell,vx,vy,wz,z,cl,cr,tq=res[o][k]
        line+=(" | CAYÓ"+" "*35) if fell else f" | {vx:+.2f} {vy:+.2f} {wz:+.2f} {z:.2f} {cl:.2f}/{cr:.2f}  {tq*100:3.0f}%"
    print(line)
if JSON_OUT:
    out={o:[dict(name=sk[0],cmd=dict(vx=sk[1],vy=sk[2],wz=sk[3],z=sk[4]),fell=bool(r[1]),vx=float(r[2]),vy=float(r[3]),wz=float(r[4]),z=float(r[5]),torque=float(r[8]))
             for sk,r in zip(SK,res[o])] for o in sys.argv[1:]}
    open(JSON_OUT,"w").write(json.dumps(out,indent=1))
env.close()
