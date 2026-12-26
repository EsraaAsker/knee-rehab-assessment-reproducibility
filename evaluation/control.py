# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: evaluation/control.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: /downloads/xaierr/results_control.json
# INVOKE: imported or run without arguments; see the module body
#
import numpy as np, pandas as pd, sys, json
sys.path.insert(0,'/downloads/xaierr')
from lib import *
df,Gt=load()
out={}
# positive control: same LOSO attribution pipeline on the correct-vs-wrong decision (all test trials)
d=df.copy(); y=(d.ec.values!=0).astype(int); g=d.subj.values
c2=d[['k0','k1','k2_','k3']].values; c3=d[['c0','c1','c2_','c3']].values
s2=loso(c2,y,g); s3=loso(c3,y,g)
out['positive_control_cw']=dict(n=int(len(d)),auc_c_l2_attrib=auc(y,s2),auc_c_l3_attrib=auc(y,s3),
                                auc_model_L2=d.D2.values.mean()*0+float(auc(y,d.D2.values)))
pts,_=boot(y,{'c_l2':s2,'model':d.D2.values},g,B=800)
out['positive_control_cw']['boot']=pts
print('positive control (true correct vs wrong, n=%d): attrib AUC %.3f, model L2 AUC %.3f'%(len(d),auc(y,s2),auc(y,d.D2.values)),flush=True)
# fingerprint: within- vs between-subject distance on standardized c_l3 (wrong trials)
for pname,pop in (('P1',df[(df.l2pred==1)&(df.ec!=0)]),('P2',df[df.ec!=0])):
    for exname,ecode in (('squat',0),('extension',1)):
        dd=pop[pop.ex==ecode]
        X=dd[['c0','c1','c2_','c3']].values; g=dd.subj.values
        X=(X-X.mean(0))/X.std(0)
        same=[];diff=[]
        n=len(X)
        rng=np.random.default_rng(0)
        for i in range(n):
            for j in range(i+1,n):
                dd_=float(np.linalg.norm(X[i]-X[j]))
                (same if g[i]==g[j] else diff).append(dd_)
        same=np.array(same);diff=np.array(diff)
        ratio=float(same.mean()/diff.mean())
        out[f'fingerprint|{pname}|{exname}']=dict(within=float(same.mean()),between=float(diff.mean()),ratio=ratio,
                                                 frac_within_smaller=float(np.mean(same<diff.mean())))
        print(pname,exname,'fingerprint ratio %.3f'%ratio,flush=True)
json.dump(out,open('/downloads/xaierr/results_control.json','w'),indent=1,default=float)
