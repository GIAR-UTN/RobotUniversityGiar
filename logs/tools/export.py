"""usage: export.py <policy folder> <stage>: checkpoint.onnx from its train_checkpoint.pt, checked against the torch actor."""
import sys,os; sys.path.append(os.getcwd()); os.environ.setdefault("SIMULATOR","mjlab")
import torch,numpy as np,onnxruntime as ort
from mjlab.rl import MjlabOnPolicyRunner
from mjlab_tasks.antagonist.graft_policy import build
env,w,run=build(4,"cpu",2,stage=sys.argv[2]); p=sys.argv[1]
run.alg.actor.load_state_dict(torch.load(p+"/train_checkpoint.pt",map_location="cpu",weights_only=False)["actor_state_dict"])
MjlabOnPolicyRunner.export_policy_to_onnx(run,p,"checkpoint.onnx")
o=w.get_observations()["actor"]; s=ort.InferenceSession(p+"/checkpoint.onnx"); n=s.get_inputs()[0]
a=np.concatenate([s.run(None,{n.name:o[i:i+1].numpy()})[0] for i in range(4)]); print("onnx vs torch max diff",float(np.abs(a-run.alg.actor.mlp(o).detach().numpy()).max()))
