# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: experiments/experiment_12/part2.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python part2.py
#
import numpy as np, json
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, accuracy_score
L=np.load('labels.npy'); subj=np.load('subj.npy'); tids=np.load('tids.npy',allow_pickle=True)
ex,ec=L//3,L%3; wrong=ec!=0
D='/downloads'
TE={F:np.load(f'te{F}.npy') for F in range(5)}
SPL={F:json.load(open(f'{D}/subject_independent_fold{F}.json')) for F in range(5)}
idx={t:i for i,t in enumerate(tids)}
TR={F:np.array([idx[t] for t in SPL[F]['train']]) for F in range(5)}
VA={F:np.array([idx[t] for t in SPL[F]['inner_val']]) for F in range(5)}
def load(cfg,F):
    z=np.load(f'{D}/infer_f{F}_{cfg}.npz')
    return z['probs'].reshape(len(L),4,16), z['emb'].reshape(len(L),4,-1)
def acc(a,b): return float(accuracy_score(a,b)) if len(a) else float('nan')
def bacc(a,b):
    try: return float(balanced_accuracy_score(a,b))
    except Exception: return float('nan')
def subj_cv(P,y,groups):
    p=np.zeros(len(y),int); ok=np.zeros(len(y),bool)
    for s in np.unique(groups):
        m=np.where(groups==s)[0]
        cnt=np.bincount(y[m],minlength=2)
        ns=min(5,cnt[cnt>0].min()) if (cnt>0).sum()>1 else 0
        if ns<2: continue
        sk=StratifiedKFold(ns,shuffle=True,random_state=0)
        for tri,tei in sk.split(m,y[m]):
            mm=LogisticRegression(max_iter=4000).fit(P[m][tri],y[m][tri])
            p[m][tei]=mm.predict(P[m][tei]); ok[m][tei]=True
    return p,ok
def icc1(v,g):
    # one-way random-effects ICC(1)
    gs=np.unique(g); k=len(gs)
    if k<3: return float('nan')
    n=len(v); gm=v.mean()
    msb=sum(len(v[g==s])*(v[g==s].mean()-gm)**2 for s in gs)/(k-1)
    msw=sum(((v[g==s]-v[g==s].mean())**2).sum() for s in gs)/(n-k)
    n0=(n-sum((v[g==s].sum()/n)**2 for s in gs)*0) # placeholder
    ns=np.array([ (g==s).sum() for s in gs])
    n0=(n-(ns**2).sum()/n)/(k-1)
    den=msb+(n0-1)*msw
    return float((msb-msw)/den) if den>0 else float('nan')
out={}
# ---- within-subject CV + k curve + ICC ----
res={}
for cfg,folds in (('modea',range(5)),('w16',range(5)),('base',[0])):
    rows=[]
    for F in folds:
        pr,emb=load(cfg,F); X=emb.mean(1)
        trall=np.concatenate([TR[F],VA[F]]); te=TE[F]
        sc=StandardScaler().fit(X[trall]); Z=sc.transform(X)
        P=PCA(n_components=min(50,Z.shape[1]),random_state=0).fit(Z[trall]).transform(Z)
        subs=np.unique(subj[trall])
        mus=np.array([P[trall][subj[trall]==s].mean(0) for s in subs])
        resid=np.concatenate([P[trall][subj[trall]==s]-P[trall][subj[trall]==s].mean(0) for s in subs])
        Sw=np.cov(resid,rowvar=False)+1e-3*np.eye(P.shape[1])
        ev,evec=np.linalg.eigh(Sw); Wm=evec@np.diag(1/np.sqrt(np.maximum(ev,1e-8)))@evec.T
        Mb=(mus-mus.mean(0))@Wm
        Ub,Sb,Vt=np.linalg.svd(Mb,full_matrices=False)
        row=dict(cfg=cfg,fold=F)
        for ename,emask in (('all',np.ones(len(L),bool)),('squat',ex==0),('extension',ex==1)):
            w=wrong&emask; trw=trall[w[trall]]; tew=te[w[te]]
            if len(tew)<10: continue
            ytr,yte=ec[trw]-1,ec[tew]-1
            g=subj[tew]
            m=LogisticRegression(max_iter=4000).fit(P[trw],ytr)
            head=pr.mean(1)[tew,5:7].argmax(1)
            d=dict(n=int(len(tew)),head_b=bacc(yte,head),probe_b=bacc(yte,m.predict(P[tew])))
            # within-subject CV
            pw,ok=subj_cv(P[tew],yte,g)
            if ok.sum()>10: d['within_b']=bacc(yte[ok],pw[ok]); d['within_n']=int(ok.sum())
            # LOSO (other held-out subjects)
            pl=np.zeros(len(tew),int)
            for s in np.unique(g):
                mt=g!=s; me=g==s
                if len(np.unique(yte[mt]))<2: pl[me]=yte[mt][0]; continue
                pl[me]=LogisticRegression(max_iter=4000).fit(P[tew][mt],yte[mt]).predict(P[tew][me])
            d['loso_b']=bacc(yte,pl)
            # subject prior (LOO within subject)
            ps=np.zeros(len(tew),int)
            for s in np.unique(g):
                me=np.where(g==s)[0]
                for i in me:
                    o=np.setdiff1d(me,[i])
                    ps[i]=np.bincount(yte[o],minlength=2).argmax() if len(o) else 0
            d['sprior_acc']=acc(yte,ps); d['sprior_b']=bacc(yte,ps)
            # identity subspace curve
            for k in (1,5,15,25):
                V,_=np.linalg.qr(Vt[:k].T)
                Pk=P-(P@V)@V.T
                mk=LogisticRegression(max_iter=4000).fit(Pk[trw],ytr)
                d[f'proj{k}_b']=bacc(yte,mk.predict(Pk[tew]))
                d[f'idE{k}']=float(np.sum((V.T@m.coef_[0])**2)/np.sum(m.coef_[0]**2))
            # ICC of model output vs truth
            marg=np.log(np.clip(pr.mean(1)[tew,5:7],1e-6,1))
            md=marg[:,1]-marg[:,0]
            d['icc_model']=icc1(md,g); d['icc_truth']=icc1(yte.astype(float),g)
            d['pred_rate_e1']=float((head==0).mean())
            row[ename]=d
        rows.append(row)
    res[cfg]=rows
out['identity2']=res
# ---- aggregation interventions ----
agg={}
for cfg,folds in (('modea',range(5)),('w16',range(5)),('base',[0])):
    rows=[]
    for F in folds:
        pr,emb=load(cfg,F); te=TE[F]; p3=pr[:,:,5:7]; p2=pr[:,:,3:5]
        row=dict(cfg=cfg,fold=F)
        for ename,emask in (('all',np.ones(len(L),bool)),('squat',ex==0),('extension',ex==1)):
            sel=te[wrong[te]&emask[te]]
            y=ec[sel]-1; pw=p3[sel]
            rules={}
            rules['mean']=pw.mean(1).argmax(1)
            rules['median']=np.median(pw,1).argmax(1)
            wp=pw.argmax(2)
            # majority vote, ties -> mean
            mv=np.zeros(len(sel),int)
            for i in range(len(sel)):
                c=np.bincount(wp[i],minlength=2)
                mv[i]=c.argmax() if c[0]!=c[1] else pw[i].mean(0).argmax()
            rules['vote']=mv
            conf=pw.max(2)
            rules['maxconf']=wp[np.arange(len(sel)),conf.argmax(1)]
            # drop the window furthest from the mean of the other three (trimmed)
            tr=np.zeros(len(sel),int)
            for i in range(len(sel)):
                best=None
                for w in range(4):
                    keep=[k for k in range(4) if k!=w]
                    q=pw[i][keep].mean(0)
                    dist=np.abs(pw[i][w]-q).sum()
                    if best is None or dist>best[0]: best=(dist,q)
                tr[i]=best[1].argmax()
            rules['trim']=tr
            rules['minconf']=wp[np.arange(len(sel)),conf.argmin(1)]
            row[ename]={k:dict(b=bacc(y,v),a=acc(y,v)) for k,v in rules.items()}
        rows.append(row)
    agg[cfg]=rows
out['aggregation']=agg
json.dump(out,open('results_part2.json','w'),indent=1,default=float)
print('done')
for cfg in res:
    for r in res[cfg]:
        for e in ('squat','extension'):
            d=r.get(e)
            if d: print(cfg,r['fold'],e,{k:(round(v,3) if isinstance(v,float) else v) for k,v in d.items()})
