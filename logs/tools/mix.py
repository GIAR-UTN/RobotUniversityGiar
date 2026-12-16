import sys,torch   # mix.py OUTDIR A.pt B.pt frac_of_B...
out,a,b=sys.argv[1:4]
L=lambda p: torch.load(p,map_location='cpu',weights_only=False)
B=L(b)['actor_state_dict']
for f in map(float,sys.argv[4:]):
    d=L(a); d['actor_state_dict']={k:v.float()*(1-f)+B[k].float()*f for k,v in d['actor_state_dict'].items()}
    torch.save(d,f"{out}_{int(round(f*100)):02d}.pt")
