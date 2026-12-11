import sys,torch   # sum.py OUTDIR BASE LOCAL KAGGLE s...  -> base + s (local-base) + s (kaggle-base); std, critic, Adam from LOCAL
o,*p=sys.argv[1:5]
L=lambda q: torch.load(q,map_location='cpu',weights_only=False)
b,x,k=[{n:v.float() for n,v in L(q)['actor_state_dict'].items()} for q in p]
for s in map(float,sys.argv[5:]):
    d=L(p[1]); d['actor_state_dict']={n:x[n] if 'std' in n else b[n]+s*(x[n]-b[n])+s*(k[n]-b[n]) for n in b}
    torch.save(d,f"{o}/sum_{round(s*100)}.pt")
