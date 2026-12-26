# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: evaluation/perm2.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: /downloads/xaierr/results_perm2.json
# INVOKE: imported or run without arguments; see the module body
#
import numpy as np, pandas as pd, sys, json
sys.path.insert(0,'/downloads/xaierr')
from lib import *
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
df,Gt=load(); out={}
# 1-NN subject identification WITHIN class (controls for a subject's E1/E2 mix)
for pname,pop in (('P1',df[(df.l2pred==1)&(df.ec!=0)]),('P2',df[df.ec!=0])):
    for exname,ecode in (('squat',0),('extension',1)):
        d=pop[pop.ex==ecode]
        for cl,cname in ((1,'E1'),(2,'E2')):
            dd=d[d.ec==cl]
            if dd.subj.nunique()<5: continue
            X=StandardScaler().fit_transform(dd[['c0','c1','c2_','c3']].values); g=dd.subj.values
            yp=cross_val_predict(KNeighborsClassifier(1),X,g,cv=5)
            out[f'knn1_within{cname}|{pname}|{exname}']=dict(n=int(len(dd)),n_subj=int(len(np.unique(g))),
                acc=float((yp==g).mean()),chance=float(1/len(np.unique(g))))
            print(pname,exname,cname,'n',len(dd),'subj',len(np.unique(g)),'1NN id',round(float((yp==g).mean()),3),'chance',round(1/len(np.unique(g)),3),flush=True)
# permutation: shuffle error type WITHIN subject (preserves each subject's E1/E2 counts)
rng=np.random.default_rng(11)
for exname,ecode in (('squat',0),('extension',1)):
    d=df[(df.l2pred==1)&(df.ec!=0)]; d=d[d.ex==ecode]
    y=(d.ec.values==2).astype(int); g=d.subj.values; c=d[['c0','c1','c2_','c3']].values
    obs=auc(y,loso(c,y,g)); null=[]
    for b in range(200):
        yp=y.copy()
        for s in np.unique(g):
            m=np.where(g==s)[0]; yp[m]=rng.permutation(yp[m])
        null.append(auc(yp,loso(c,yp,g)))
    null=np.array(null)
    out[f'perm_within_subject|{exname}']=dict(obs=obs,null_mean=float(null.mean()),null_sd=float(null.std()),
        p_greater=float((null>=obs).mean()),p_two_sided=float((np.abs(null-0.5)>=abs(obs-0.5)).mean()),n_perm=200)
    print(exname,'within-subject perm: obs',round(obs,3),'null',round(null.mean(),3),'+-',round(null.std(),3),
          'p_greater',float((null>=obs).mean()),flush=True)
json.dump(out,open('/downloads/xaierr/results_perm2.json','w'),indent=1,default=float)
