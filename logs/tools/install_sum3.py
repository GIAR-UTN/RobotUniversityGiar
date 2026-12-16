import json,shutil,os,sys,torch,onnx,numpy as np,onnxruntime as ort
from onnx import numpy_helper as nh
R='policies/g1edu_antagonist_walk_far_'; O='logs/kaggle_walk_far3/'
ev={os.path.basename(e['checkpoint']):e for e in json.load(open(O+'gate_mix.json'))}
prev=json.load(open(O+'gate_mix.json'))[1]['score']
def build(ck,src,out):
    sd=torch.load(ck,map_location='cpu',weights_only=False)['actor_state_dict']
    m=onnx.load(src); hit=set()
    for t in m.graph.initializer:
        k=next((k for k in sd if t.name==k or t.name.endswith('.'+k) or (k.startswith('mlp') and t.name.endswith(k))),None)
        if k and 'std' not in k:
            assert tuple(t.dims)==tuple(sd[k].shape),(t.name,k)
            t.CopyFrom(nh.from_array(sd[k].numpy().astype(np.float32),t.name)); hit.add(k)
    assert hit=={k for k in sd if 'std' not in k},(hit,[t.name for t in m.graph.initializer])
    onnx.save(m,out)
    s=ort.InferenceSession(out); i=s.get_inputs(); x=np.random.randn(1,i[0].shape[1]).astype(np.float32)
    h=torch.tensor(x)
    ks=sorted({int(k.split('.')[1]) for k in sd if k.startswith('mlp')})
    for n in ks:
        h=h@sd[f'mlp.{n}.weight'].float().T+sd[f'mlp.{n}.bias'].float()
        if n!=ks[-1]: h=torch.nn.functional.elu(h)
    y=s.run(None,{i[0].name:x,**{j.name:np.zeros([d if isinstance(d,int) else 1 for d in j.shape],np.float32) for j in i[1:]}})[0]
    print('parity',out,float(np.abs(y-h.numpy()).max()))
src=R+'v16/checkpoint.onnx'
build(R+'v16/train_checkpoint.pt',src,'/tmp/_v16chk.onnx'); os.remove('/tmp/_v16chk.onnx')
for f,n,s in (('sum_75.pt','v17',0.75),):
    d=R+n; assert not os.path.exists(d); os.makedirs(d)
    build(O+'mix/'+f,src,d+'/checkpoint.onnx'); shutil.copy(O+'mix/'+f,d+'/train_checkpoint.pt')
    json.dump({"task":"Rugiar-G1Edu-Antagonist","stage":"walk_far","simulator":"mjlab","category":"g1edu-mjlab-antagonist","base_policy":"g1edu_antagonist_walk_far_v16",
     "trained_via":f"weight sum: v14 + {s} (v16 - v14) + {s} (Kaggle walk-far v3 model_1145 - v14), walk_far_eval.py gate k 24","gate":ev[f],"previous_score":prev},open(d+'/meta.json','w'),indent=1)
    os.symlink(os.path.abspath(d),'../RobotUniversityGiar-hands/'+d)
