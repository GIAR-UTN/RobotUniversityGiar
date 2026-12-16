"""Held sticks in walk_point: pelvis height, speed and heading. usage: held.py "[ckpt or dict(teacher overrides), ...]" [k]"""
import sys,os,math; sys.path.append(os.getcwd()); os.environ.setdefault("SIMULATOR","mjlab")
import torch
from mjlab_tasks.antagonist import mdp
from mjlab_tasks.antagonist.graft_policy import build
from mjlab_tasks.antagonist.point_teacher import PointTeacher
A=('policies/g1edu_antagonist_walk_far_v17/train_checkpoint.pt','../RobotUniversityGiar-hands/policies/g1edu_hands_v6_8/train_checkpoint.pt')
V=eval(sys.argv[1]); K=int(sys.argv[2]) if len(sys.argv)>2 else 12
C=[(f"{h} {d} lv{lv:g}",m,a,lv) for lv in (1.557,1.28,1.1) for h,m in (("both",(1,1)),("left",(1,0)),("right",(0,1))) for d,a in (("ahead",0.),("back",math.pi),("side",math.pi/2))]
n=K*len(C); env,w,run=build(n,"cpu",8,"Rugiar-G1Edu-Antagonist",stage="walk_point")
c=env.command_manager.get_term(mdp.COMMAND); rob=env.scene["robot"]
rep=lambda i:torch.tensor([x[i] for x in C],dtype=torch.float32).repeat_interleave(K,0)
mag,ang,lv=rep(1),rep(2),rep(3)
def order(j):
    c.give_far(j,ang[j].unsqueeze(-1).expand(-1,2),lv[j].unsqueeze(-1).expand(-1,2).clamp(max=c.figure.outer),mag[j],torch.ones(len(j),dtype=torch.bool)); c.target_w[j,:,2]=0.1; c.time_left[j]=1e9
for v in V:
    t=None
    if isinstance(v,dict): t=type('T',(PointTeacher,),v)(env,*A)
    else: run.alg.actor.load_state_dict(torch.load(v,map_location="cpu",weights_only=False)["actor_state_dict"])
    act=t.raw if t else run.alg.actor.mlp
    torch.manual_seed(0); env.reset(); order(torch.arange(n)); env.command_manager.compute(0.); obs=w.get_observations()
    if t: t.reset(torch.arange(n))
    Z=[];S=[];fell=torch.zeros(n,dtype=torch.bool)
    for i in range(400):
        with torch.no_grad(): obs,_,d,ex=w.step(act(obs["actor"]))
        if t: t.after_step(d.nonzero().flatten())
        fell|=d.bool()&~ex.get("time_outs",torch.zeros_like(d)).bool()
        if d.any(): order(d.nonzero().flatten())
        vel=rob.data.root_link_lin_vel_w[:,:2]; Z.append(rob.data.root_link_pos_w[:,2].clone()); S.append(vel[:,0]*c.heading_yaw0.cos()+vel[:,1]*c.heading_yaw0.sin())
    Z,S=torch.stack(Z),torch.stack(S); e=c.heading_error().abs().rad2deg()
    print("==",v); print(f"{'case':22} z@1s z@2s z_min z_end  speed_end face falls")
    for k,x in enumerate(C):
        s=slice(k*K,(k+1)*K); print(f"{x[0]:22} {Z[50,s].mean():.2f} {Z[100,s].mean():.2f} {Z[:,s].min(0)[0].mean():.2f}  {Z[-100:,s].mean():.2f}   {S[-100:,s].mean():.2f}     {e[s].mean():3.0f}  {int(fell[s].sum())}/{K}",flush=True)
