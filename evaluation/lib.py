# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: evaluation/lib.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import rankdata
D='/downloads/xaierr'
def load():
    df=pd.read_csv(f'{D}/trials.csv')
    G=np.concatenate([np.load(f'{D}/g_f{F}.npy') for F in range(5)],0)
    order=np.load(f'{D}/g_order.npy'); gmap={int(i):k for k,i in enumerate(order)}
    Gt=G[[gmap[int(i)] for i in df['i']]]
    return df,Gt
def auc(y,s):
    y=np.asarray(y); s=np.asarray(s); n1=int(y.sum()); n0=len(y)-n1
    if n1==0 or n0==0: return np.nan
    r=rankdata(s); return float((r[y==1].sum()-n1*(n1+1)/2)/(n1*n0))
def loso(X,y,g,C=0.1,emb=False):
    X=np.asarray(X,float); y=np.asarray(y,int); p=np.zeros(len(y))
    for s in np.unique(g):
        te=g==s; tr=~te
        if te.sum()==0 or len(np.unique(y[tr]))<2: p[te]=0.0; continue
        Xtr,Xte=X[tr],X[te]
        sc=StandardScaler().fit(Xtr); Xtr=sc.transform(Xtr); Xte=sc.transform(Xte)
        if emb:
            nc=min(10,Xtr.shape[1],max(2,len(Xtr)//20))
            pc=PCA(n_components=nc,random_state=0).fit(Xtr); Xtr=pc.transform(Xtr); Xte=pc.transform(Xte)
        m=LogisticRegression(max_iter=2000,C=C).fit(Xtr,y[tr])
        p[te]=m.decision_function(Xte)
    return p
def boot(y,scores,groups,B=1500,seed=0):
    rng=np.random.default_rng(seed); y=np.asarray(y); g=np.asarray(groups)
    subs=np.unique(g); idxs=[np.where(g==s)[0] for s in subs]
    keys=list(scores); vals={k:[] for k in keys}; diffs={}
    base={k:auc(y,scores[k]) for k in keys}
    for _ in range(B):
        pick=rng.integers(0,len(subs),len(subs))
        ii=np.concatenate([idxs[j] for j in pick]); yy=y[ii]
        if len(np.unique(yy))<2: continue
        cur={k:auc(yy,scores[k][ii]) for k in keys}
        for k in keys: vals[k].append(cur[k])
        for k in keys:
            if k!='model': diffs.setdefault(k,[]).append(cur[k]-cur['model'])
    pct=lambda v:(float(np.percentile(v,2.5)),float(np.percentile(v,97.5)))
    return {k:dict(point=base[k],ci=list(pct(vals[k]))) for k in keys}, {k:dict(point=base[k]-base['model'],ci=list(pct(v))) for k,v in diffs.items()}
def feats(d,Gt,idx):
    c3=d[['c0','c1','c2_','c3']].values; c2=d[['k0','k1','k2_','k3']].values
    sh3=np.abs(c3)/np.maximum(np.abs(c3).sum(1,keepdims=True),1e-12)
    sh2=np.abs(c2)/np.maximum(np.abs(c2).sum(1,keepdims=True),1e-12)
    return {'c_l3':c3,'c_l2':c2,'c_both':np.hstack([c3,c2]),'shape':np.hstack([sh3,sh2]),
            'emb':Gt[idx].reshape(len(idx),-1)}
