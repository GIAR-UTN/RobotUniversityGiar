import json,glob,torch   # v17 + g * mean(block - v17), over the blocks trained from v17 with the new rewards
L=lambda q: torch.load(q,map_location='cpu',weights_only=False)
st=json.load(open('policies/g1edu_antagonist_walk_far_chain/chain.json'))
bl=[b for b in st['blocks'] if 'eval' in b and b['name'] in [f'walk_far_b{i}' for i in range(31,39)]]
for b in bl: print(b['name'],b['eval']['score'],b['eval']['run_m_s'],b['eval']['face_deg'],b['eval']['fall_rate'])
base='policies/g1edu_antagonist_walk_far_v17/train_checkpoint.pt'; B=L(base)['actor_state_dict']
A=[L(b['train_checkpoint'])['actor_state_dict'] for b in bl]
K=L(glob.glob('logs/kaggle_walk_far4/runs/*/model_1100.pt')[0])['actor_state_dict']
def out(n,f):
    d=L(base); d['actor_state_dict']={k:B[k] if 'std' in k else f(k) for k in B}; torch.save(d,f'logs/walk_far_v17_sum/{n}.pt')
m=lambda k: sum(a[k]-B[k] for a in A)/len(A)
for g in (1,2,3): out(f'mean_x{g}',lambda k:B[k]+g*m(k))
out('mean_x1_k4',lambda k:B[k]+m(k)+.5*(K[k]-B[k]))
out('mean_x2_k4',lambda k:B[k]+2*m(k)+.5*(K[k]-B[k]))
