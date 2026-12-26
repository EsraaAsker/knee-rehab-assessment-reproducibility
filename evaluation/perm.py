# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: evaluation/perm.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: /downloads/xaierr/results_perm.json
# INVOKE: imported or run without arguments; see the module body
#
import numpy as np, pandas as pd, sys, json
sys.path.insert(0,'/downloads/xaierr')
from lib import *
df,Gt=load()
out={}
# ---- positive control: same LOSO pipeline on the uncentred per-window margins (the decision itself)
for pname,pop in (('P1',df[(df.l2pred==1)&(df.ec!=0)]),('P2',df[df.ec!=0])):
    for exname,ecode in (('squat',0),('extension',1)):
        d=pop[pop.ex==ecode]; y=(d.ec.values==2).astype(int); g=d.subj.values
        u=d[['d0','d1','d2','d3']].values; c=d[['c0','c1','c2_','c3']].values
        s_u=loso(u,y,g); s_c=loso(c,y,g)
        out[f'control|{pname}|{exname}']=dict(n=int(len(d)),auc_uncentred_margins=auc(y,s_u),
            auc_centred_attribution=auc(y,s_c),auc_model_margin=auc(y,d.D.values))
        print(pname,exname,'uncentred',round(auc(y,s_u),3),'centred',round(auc(y,s_c),3),'model',round(auc(y,d.D.values),3),flush=True)
# L2 control: correct-vs-wrong from uncentred L2 margins (all trials)
d=df; y2=(d.ec.values!=0).astype(int); g=d.subj.values
u2=d[['k0','k1','k2_','k3']].values
s=loso(u2,y2,g)
out['control|L2|uncentred']=dict(n=int(len(d)),auc=auc(y2,s),auc_model=d.D2.values.mean()*0+float(auc(y2,d.D2.values)))
print('L2 uncentred margins AUC',round(auc(y2,s),3),'model L2 AUC',round(auc(y2,d.D2.values),3),flush=True)
# ---- 1-NN subject identification (assumption-light fingerprint check)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
for pname,pop in (('P1',df[(df.l2pred==1)&(df.ec!=0)]),('P2',df[df.ec!=0])):
    for exname,ecode in (('squat',0),('extension',1)):
        d=pop[pop.ex==ecode]
        X=StandardScaler().fit_transform(d[['c0','c1','c2_','c3']].values); g=d.subj.values
        yp=cross_val_predict(KNeighborsClassifier(1),X,g,cv=5)
        out[f'knn1|{pname}|{exname}']=dict(acc=float((yp==g).mean()),chance=float(1/len(np.unique(g))))
        print(pname,exname,'1NN subject id',round(float((yp==g).mean()),3),'chance',round(1/len(np.unique(g)),3),flush=True)
# ---- permutation test on the centred attribution AUC
rng=np.random.default_rng(7)
for exname,ecode in (('squat',0),('extension',1)):
    d=df[(df.l2pred==1)&(df.ec!=0)]; d=d[d.ex==ecode]
    y=(d.ec.values==2).astype(int); g=d.subj.values; c=d[['c0','c1','c2_','c3']].values
    obs=auc(y,loso(c,y,g)); null=[]
    for b in range(200):
        yp=rng.permutation(y)
        null.append(auc(yp,loso(c,yp,g)))
    null=np.array(null)
    p2=float((np.abs(null-0.5)>=abs(obs-0.5)).mean()); p1=float((null>=obs).mean())
    out[f'perm|{exname}']=dict(obs=obs,null_mean=float(null.mean()),null_sd=float(null.std()),p_two_sided=p2,p_one_sided_greater=p1,n_perm=200)
    print(exname,'perm: obs',round(obs,3),'null',round(null.mean(),3),'+-',round(null.std(),3),'p2',p2,flush=True)
json.dump(out,open('/downloads/xaierr/results_perm.json','w'),indent=1,default=float)
