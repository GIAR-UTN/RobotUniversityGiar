import sys,os,json; sys.path.append(os.getcwd()); sys.path.append('legged_gym/scripts')
import walk_point_eval as E
from mjlab_tasks.antagonist.point_teacher import PointTeacher
A=('policies/g1edu_antagonist_walk_far_v17/train_checkpoint.pt','../RobotUniversityGiar-hands/policies/g1edu_hands_v6_8/train_checkpoint.pt')
V=eval(sys.argv[1]); k=int(sys.argv[2])
mk=lambda v:(lambda env:type('T',(PointTeacher,),v)(env,*A))
res=E.evaluate([mk(v) for v in V],k=k,threads=10)
for v,r in zip(V,res):
    print(v,{x:y for x,y in r.items() if x not in('cases','checkpoint')})
    print('    ',{c:(d['hand_cm'],d['pelvis_m'],d['falls']) for c,d in r['cases'].items() if c.startswith(('edge','mid','spot'))})
