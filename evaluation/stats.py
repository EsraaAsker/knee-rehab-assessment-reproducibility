# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: evaluation/stats.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: /downloads/xaierr/results_stats.json
# INVOKE: imported or run without arguments; see the module body
#
import numpy as np, pandas as pd, json, sys
sys.path.insert(0,'/downloads/xaierr')
from lib import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
from scipy.stats import mannwhitneyu
df,Gt=load()
def cliffs(a,b):
    a=np.asarray(a);b=np.asarray(b)
    gt=np.sum(a[:,None]>b[None,:]); lt=np.sum(a[:,None]<b[None,:])
    return float((gt-lt)/(len(a)*len(b)))
def icc(v,g):
    dd=pd.DataFrame({'s':g,'v':v}); msb=dd.groupby('s').v.mean().var(ddof=1); msw=dd.groupby('s').v.var(ddof=1).mean()
    n=dd.groupby('s').size().mean()
    return float((msb-msw)/(msb+(n-1)*msw)) if (msb+(n-1)*msw)>0 else float('nan')
def within_cv(X,y,g):
    p=np.full(len(y),np.nan)
    for s in np.unique(g):
        m=g==s
        if m.sum()<8 or len(np.unique(y[m]))<2: continue
        for j in np.where(m)[0]:
            tr=m.copy(); tr[j]=False
            if len(np.unique(y[tr]))<2: p[j]=0.0; continue
            sc=StandardScaler().fit(X[tr])
            p[j]=LogisticRegression(max_iter=2000,C=0.1).fit(sc.transform(X[tr]),y[tr]).decision_function(sc.transform(X[[j]]))[0]
    return p
OUT={}
for pname in ('P1','P2'):
    for exname in ('squat','extension','pooled'):
        f=f'/downloads/xaierr/scores_{pname}_{exname}.npz'
        try: z=np.load(f,allow_pickle=True)
        except FileNotFoundError: continue
        y=z['y']; g=z['g']; idx=z['idx']
        pop=df[(df.l2pred==1)&(df.ec!=0)] if pname=='P1' else df[df.ec!=0]
        d=(pop if exname=='pooled' else pop[pop.ex=={'squat':0,'extension':1}[exname]]).loc[idx]
        sc={k:z[k] for k in z.files if k not in ('y','g','idx')}
        pts,diffs=boot(y,sc,g,B=1500)
        o={'n':int(len(y)),'n_subj':int(len(np.unique(g))),'e1':int((y==0).sum()),'e2':int((y==1).sum())}
        o['auc']=pts; o['diff_vs_model']=diffs
        # per-fold AUC
        o['per_fold']={k:[float(auc(y[d.fold.values==F],v[d.fold.values==F])) for F in sorted(d.fold.unique())] for k,v in sc.items()}
        # per-subject AUC of the cross-subject model score (sign-flip diagnostic)
        psa={}
        for k in ('model','c_l3','c_l2','emb'):
            per={}
            for s in np.unique(g):
                m=g==s
                if m.sum()>=8 and len(np.unique(y[m]))==2: per[int(s)]=round(float(auc(y[m],sc[k][m])),3)
            psa[k]=per
        o['per_subject_auc']=psa
        # within-subject CV
        F3=d[['c0','c1','c2_','c3']].values; F2=d[['k0','k1','k2_','k3']].values
        pw3=within_cv(F3,y,g); ok=~np.isnan(pw3)
        o['within_c_l3']=dict(auc=float(auc(y[ok],pw3[ok])),n=int(ok.sum()),n_subj=int(len(np.unique(g[ok]))))
        pw2=within_cv(F2,y,g); ok2=~np.isnan(pw2)
        o['within_c_l2']=dict(auc=float(auc(y[ok2],pw2[ok2])),n=int(ok2.sum()))
        # per-subject within AUC (LOTO scores restricted to subject)
        perw={}
        for s in np.unique(g):
            m=g==s
            if m.sum()>=10 and len(np.unique(y[m]))==2:
                perw[int(s)]=round(float(auc(y[m],pw3[m])),3)
        o['per_subject_within_auc']=perw
        # univariate
        uni={}
        for col in ('c0','c1','c2_','c3','k0','k1','k2_','k3','agree3','nflip3','agree2'):
            a=d[col].values[y==0]; b=d[col].values[y==1]
            sub=pd.DataFrame({'s':g,'v':d[col].values,'y':y}).groupby(['s','y'])['v'].mean().reset_index()
            a2=sub[sub.y==0]['v'].values; b2=sub[sub.y==1]['v'].values
            p2=float(mannwhitneyu(a2,b2,alternative='two-sided').pvalue) if len(a2)>2 and len(b2)>2 else None
            uni[col]=dict(e1=float(a.mean()),e2=float(b.mean()),cliffs=cliffs(a,b),p_trial=float(mannwhitneyu(a,b).pvalue),p_subject=p2)
        o['univariate']=uni
        o['icc']=dict(c_l3=[icc(d[c].values,g) for c in ('c0','c1','c2_','c3')],
                      c_l2=[icc(d[c].values,g) for c in ('k0','k1','k2_','k3')],
                      model_margin=icc(d.D.values,g),truth=icc(d.ec.values.astype(float),g))
        # subject identity from attribution features
        Xs=StandardScaler().fit_transform(F3)
        yp=cross_val_predict(LogisticRegression(max_iter=2000),Xs,g,cv=5)
        o['subject_from_attrib']=dict(acc=float((yp==g).mean()),chance=float(1/len(np.unique(g))))
        # label balance per subject (context)
        o['label_balance']=float(np.mean([abs(2*y[g==s].mean()-1) for s in np.unique(g) if (g==s).sum()>=5]))
        OUT[f'{pname}|{exname}']=o
        print(pname,exname,'model',round(pts['model']['point'],3),pts['model']['ci'],'c_l3',round(pts['c_l3']['point'],3),pts['c_l3']['ci'],
              'diff',round(diffs['c_l3']['point'],3),diffs['c_l3']['ci'],'within',round(o['within_c_l3']['auc'],3),flush=True)
json.dump(OUT,open('/downloads/xaierr/results_stats.json','w'),indent=1,default=float)
print('saved')
