# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: experiments/experiment_12/core.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python core.py
#
import numpy as np, json, os
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score, accuracy_score

D='/downloads'
L=np.load('labels.npy'); subj=np.load('subj.npy'); tids=np.load('tids.npy',allow_pickle=True)
ex,ec=L//3,L%3; wrong=ec!=0
TE={F:np.load(f'te{F}.npy') for F in range(5)}
SPL={F:json.load(open(f'{D}/subject_independent_fold{F}.json')) for F in range(5)}
idx={t:i for i,t in enumerate(tids)}
TR={F:np.array([idx[t] for t in SPL[F]['train']]) for F in range(5)}
VA={F:np.array([idx[t] for t in SPL[F]['inner_val']]) for F in range(5)}

def load(cfg,F):
    z=np.load(f'{D}/infer_f{F}_{cfg}.npz')
    pr=z['probs'].reshape(len(L),4,16); emb=z['emb'].reshape(len(L),4,-1)
    return pr, emb

def acc(a,b): return float(accuracy_score(a,b)) if len(a) else float('nan')
def bacc(a,b):
    try: return float(balanced_accuracy_score(a,b))
    except Exception: return float('nan')

def logit(Xtr,ytr,Xte,C=1.0):
    if len(np.unique(ytr))<2: return None
    m=LogisticRegression(max_iter=4000,C=C).fit(Xtr,ytr)
    return m.predict(Xte), m

out={}
CFGS=[('modea',range(5)),('w16',range(5)),('base',[0])]

# ---------- A. level 1 ----------
A={}
for cfg,folds in CFGS:
    rows=[]
    for F in folds:
        pr,emb=load(cfg,F); te=TE[F]
        p1=pr[:,:,0:3]; tpred=p1.mean(1)[te].argmax(1)
        wpred=p1[te].argmax(2)
        unan=(wpred==wpred[:,[0]]).all(1).mean()
        agree=(wpred==tpred[:,None]).mean()
        row=dict(cfg=cfg,fold=F,n=len(te),
                 acc=acc(ex[te],tpred),
                 unan=float(unan), win_agree=float(agree),
                 conf=float(p1.mean(1)[te].max(1).mean()),
                 rec_sq=float((tpred[ex[te]==0]==0).mean()) if (ex[te]==0).sum() else float('nan'),
                 rec_ext=float((tpred[ex[te]==1]==1).mean()) if (ex[te]==1).sum() else float('nan'),
                 rec_gait=float((tpred[ex[te]==2]==2).mean()) if (ex[te]==2).sum() else float('nan'))
        rows.append(row)
    A[cfg]=rows
out['L1']=A
print('L1 done', json.dumps(A['modea'][0]))

# ---------- B. L3 window attribution ----------
B={}
for cfg,folds in CFGS:
    rows=[]
    for F in folds:
        pr,emb=load(cfg,F); te=TE[F]
        p3=pr[:,:,5:7]
        sel=te[wrong[te]]
        mean_p=p3.mean(1)
        tpred=mean_p[sel].argmax(1)
        pw=p3[sel]                       # n,4,2
        dw=pw[:,:,1]-pw[:,:,0]           # n,4
        dbar=dw.mean(1,keepdims=True)
        c=(dw-dbar)/4.0                  # exact additive contribution
        wpred=pw.argmax(2)
        unan=(wpred==wpred[:,[0]]).all(1)
        agree=(wpred==tpred[:,None])
        # leave-one-window-out
        flips=np.zeros((len(sel),4),bool)
        for w in range(4):
            keep=[k for k in range(4) if k!=w]
            alt=pw[:,keep].mean(1).argmax(1)
            flips[:,w]=alt!=tpred
        top=c.argmax(1)
        absC=np.abs(c); share=absC.max(1)/np.maximum(absC.sum(1),1e-12)
        conc=share>0.5
        for e,name in ((0,'squat'),(1,'extension'),(2,'gait'),(None,'all')):
            m=np.ones(len(sel),bool) if e is None else (ex[sel]==e)
            if m.sum()<5: continue
            rows.append(dict(cfg=cfg,fold=F,ex=name,n=int(m.sum()),
                l3=bacc(ec[sel][m]-1,tpred[m]),
                unan=float(unan[m].mean()),
                win_agree=float(agree[m].mean()),
                winacc=[round(acc(ec[sel][m]-1, wpred[m][:,w]),3) for w in range(4)],
                contrib_share=[round(float(np.abs(c[m][:,w]).mean()/np.abs(c[m]).mean()),3) for w in range(4)],
                top_share_mean=float(share[m].mean()),
                frac_conc=float(conc[m].mean()),
                flip_any=float(flips[m].any(1).mean()),
                flip_rate=[round(float(flips[m][:,w].mean()),3) for w in range(4)],
                mean_abs_margin=float(np.abs(dw[m]).mean())))
    B[cfg]=rows
out['L3_window']=B
print('B done')
print(json.dumps(B['modea'][0]))

# ---------- C/D. identity vs signal ----------
def identity_analysis(cfg,F,only_ex=None,k_id=5,seed=0):
    pr,emb=load(cfg,F)
    X=emb.mean(1)   # trial-level embedding (mean of 4 windows) -- as the probe uses
    te=TE[F]; tr=TR[F]; va=VA[F]
    trall=np.concatenate([tr,va])
    sc=StandardScaler().fit(X[trall])
    Z=sc.transform(X)
    nc=min(50,Z.shape[1])
    pca=PCA(n_components=nc,random_state=0).fit(Z[trall])
    P=pca.transform(Z)
    res=dict(cfg=cfg,fold=F,n_pca=nc)
    # replicate identity probe on all trials
    y=subj
    cv=StratifiedKFold(5,shuffle=True,random_state=0)
    yp=cross_val_predict(LogisticRegression(max_iter=2000),P,y,cv=cv)
    res['probe_all']=acc(y,yp)
    rec={int(s):float((yp[y==s]==s).mean()) for s in np.unique(y)}
    # identity subspace from TRAIN subjects only
    subs=np.unique(subj[trall])
    mus=np.array([P[trall][subj[trall]==s].mean(0) for s in subs])
    resid=np.concatenate([P[trall][subj[trall]==s]-P[trall][subj[trall]==s].mean(0) for s in subs])
    Sw=np.cov(resid,rowvar=False)+1e-3*np.eye(P.shape[1])
    ev,evec=np.linalg.eigh(Sw); W=evec@np.diag(1/np.sqrt(np.maximum(ev,1e-8)))@evec.T
    Mb=(mus-mus.mean(0))@W
    Ub,Sb,Vt=np.linalg.svd(Mb,full_matrices=False)
    V,_=np.linalg.qr(Vt[:k_id].T)   # orthonormal identity directions in P space
    res['id_energy_top']=float((Sb[:k_id]**2/np.sum(Sb**2)).sum())
    def run(mask_ex=None,label='all'):
        w=wrong.copy()
        if mask_ex is not None: w &= (ex==mask_ex)
        trw=trall[w[trall]]; tew=te[w[te]]
        if len(tew)<10 or w[trall].sum()<20: return None
        ytr=ec[trw]-1; yte=ec[tew]-1
        o={}
        base=logit(P[trw],ytr,P[tew])
        if base is None: return None
        pred,m=base
        o['n']=int(len(tew)); o['probe_acc']=acc(yte,pred); o['probe_bacc']=bacc(yte,pred)
        o['head_acc']=acc(yte,pr.mean(1)[tew,5:7].argmax(1))
        o['head_bacc']=bacc(yte,pr.mean(1)[tew,5:7].argmax(1))
        # energy of probe direction in identity subspace
        wv=m.coef_[0]; o['id_energy_in_w']=float(np.sum((V.T@wv)**2)/np.sum(wv**2))
        # project out identity subspace
        Pp=P-(P@V)@V.T
        pred2,_=logit(Pp[trw],ytr,Pp[tew])
        o['proj_acc']=acc(yte,pred2); o['proj_bacc']=bacc(yte,pred2)
        # LOSO among test subjects
        tesub=subj[tew]; p_loso=np.zeros(len(tew),int)
        for s in np.unique(tesub):
            mtr=tesub!=s; mte=tesub==s
            if len(np.unique(yte[mtr]))<2: p_loso[mte]=yte[mtr][0]; continue
            mm=LogisticRegression(max_iter=4000).fit(P[tew][mtr],yte[mtr])
            p_loso[mte]=mm.predict(P[tew][mte])
        o['loso_acc']=acc(yte,p_loso); o['loso_bacc']=bacc(yte,p_loso)
        # within-subject CV
        p_win=np.zeros(len(tew),int); ok=np.zeros(len(tew),bool)
        for s in np.unique(tesub):
            mte=tesub==s
            if len(np.unique(yte[mte]))<2 or mte.sum()<6: continue
            mm=LogisticRegression(max_iter=4000).fit(P[tew][mte],yte[mte])
            p_win[mte]=mm.predict(P[tew][mte]); ok[mte]=True
        if ok.sum()>10:
            o['within_acc']=acc(yte[ok],p_win[ok]); o['within_bacc']=bacc(yte[ok],p_win[ok]); o['within_n']=int(ok.sum())
        # subject-prior baseline (leave-one-out within subject, on TRUE labels)
        p_sp=np.zeros(len(tew),int)
        for s in np.unique(tesub):
            mte=np.where(tesub==s)[0]
            for i in mte:
                others=np.setdiff1d(mte,[i])
                p_sp[i]=np.bincount(yte[others],minlength=2).argmax() if len(others) else 0
        o['subject_prior_acc']=acc(yte,p_sp); o['subject_prior_bacc']=bacc(yte,p_sp)
        # nearest-train-subject predictor: majority L3 class of nearest train subject centroid
        trsub=np.unique(subj[trw])
        cent=np.array([P[trw][subj[trw]==s].mean(0) for s in trsub])
        maj=np.array([np.bincount(ytr[subj[trw]==s],minlength=2).argmax() for s in trsub])
        d=((P[tew][:,None,:]-cent[None])**2).sum(-1)
        o['nearest_subject_acc']=acc(yte,maj[d.argmin(1)])
        # per-subject L3 accuracy + identity recall
        ps={}
        for s in np.unique(tesub):
            m=tesub==s
            ps[int(s)]=dict(n=int(m.sum()),l3=acc(yte[m],pr.mean(1)[tew,5:7].argmax(1)[m]),
                            idrec=rec.get(int(s),np.nan))
        o['per_subject']=ps
        return o
    res['all']=run(None,'all')
    res['squat']=run(0,'squat')
    res['extension']=run(1,'extension')
    return res

C={}
for cfg,folds in CFGS:
    C[cfg]=[identity_analysis(cfg,F) for F in folds]
    print('C done',cfg, json.dumps({k:(C[cfg][0]['all'] or {}).get(k) for k in ('probe_acc','n','probe_acc')}), flush=True)
out['identity']=C
json.dump(out,open('results_part1.json','w'),indent=1,default=float)
print('saved')
