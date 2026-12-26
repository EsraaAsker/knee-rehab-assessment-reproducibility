# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: experiments/experiment_13/scores.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python scores.py
#
import numpy as np, pandas as pd, json, sys
sys.path.insert(0,'/downloads/xaierr')
from lib import *
df,Gt=load()
POPS={'P1':df[(df.l2pred==1)&(df.ec!=0)].copy(),'P2':df[df.ec!=0].copy()}
for pname,pop in POPS.items():
    for exname,excode in (('squat',0),('extension',1),('gait',2),('pooled',None)):
        d=pop if excode is None else pop[pop.ex==excode]
        if len(d)<60: print(pname,exname,'skip',len(d),flush=True); continue
        y=(d.ec.values==2).astype(int); g=d.subj.values; idx=d.index.values
        F=feats(d,Gt,idx)
        sc={'model':d.D.values}
        for k,X in F.items(): sc[k]=loso(X,y,g,emb=(k=='emb'))
        sc['D+c_l3']=loso(np.hstack([d.D.values[:,None],F['c_l3']]),y,g)
        np.savez(f'/downloads/xaierr/scores_{pname}_{exname}.npz',**sc,y=y,g=g,idx=idx)
        print(pname,exname,len(d),{k:round(auc(y,v),3) for k,v in sc.items()},flush=True)
