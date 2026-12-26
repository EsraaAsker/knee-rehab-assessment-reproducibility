# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: evaluation/scores.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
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
