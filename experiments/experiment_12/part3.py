# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: experiments/experiment_12/part3.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python part3.py
#
import numpy as np, json
from sklearn.metrics import balanced_accuracy_score, accuracy_score
L=np.load('labels.npy'); subj=np.load('subj.npy'); tids=np.load('tids.npy',allow_pickle=True)
ex,ec=L//3,L%3; wrong=ec!=0
D='/downloads'
TE={F:np.load(f'te{F}.npy') for F in range(5)}
SPL={F:json.load(open(f'{D}/subject_independent_fold{F}.json')) for F in range(5)}
idx={t:i for i,t in enumerate(tids)}
VA={F:np.array([idx[t] for t in SPL[F]['inner_val']]) for F in range(5)}
def load(cfg,F):
    z=np.load(f'{D}/infer_f{F}_{cfg}.npz'); return z['probs'].reshape(len(L),4,16)
def rules(pw):
    out={}
    out['mean']=pw.mean(1).argmax(1)
    out['median']=np.median(pw,1).argmax(1)
    wp=pw.argmax(2); conf=pw.max(2)
    mv=np.zeros(len(pw),int)
    for i in range(len(pw)):
        c=np.bincount(wp[i],minlength=2); mv[i]=c.argmax() if c[0]!=c[1] else pw[i].mean(0).argmax()
    out['vote']=mv
    out['maxconf']=wp[np.arange(len(pw)),conf.argmax(1)]
    out['minconf']=wp[np.arange(len(pw)),conf.argmin(1)]
    tr=np.zeros(len(pw),int)
    for i in range(len(pw)):
        best=None
        for w in range(4):
            q=pw[i][[k for k in range(4) if k!=w]].mean(0)
            dist=np.abs(pw[i][w]-q).sum()
            if best is None or dist>best[0]: best=(dist,q)
        tr[i]=best[1].argmax()
    out['trim']=tr
    return out
def bacc(y,v):
    try: return float(balanced_accuracy_score(y,v))
    except Exception: return float('nan')
res={}
for cfg in ('modea','w16','base'):
    rows=[]
    for F in range(5):
        try: p3=load(cfg,F)[:,:,5:7]
        except FileNotFoundError: continue
        row=dict(cfg=cfg,fold=F)
        for nm,selmask in (('test_squat',TE[F][wrong[TE[F]]&(ex[TE[F]]==0)]),
                           ('test_all',TE[F][wrong[TE[F]]]),
                           ('val_squat',VA[F][wrong[VA[F]]&(ex[VA[F]]==0)])):
            y=ec[selmask]-1; pw=p3[selmask]
            r=rules(pw)
            row[nm]={k:dict(b=bacc(y,v),a=float(accuracy_score(y,v)),n=int(len(y))) for k,v in r.items()}
        # rule chosen on inner_val squat, evaluated on test squat
        rv=row['val_squat']; best=max(rv,key=lambda k:rv[k]['b'])
        row['picked_on_val']=best; row['picked_test_b']=row['test_squat'][best]['b']
        rows.append(row)
    res[cfg]=rows
json.dump(res,open('results_part3.json','w'),indent=1,default=float)
for cfg,rows in res.items():
    print('--',cfg)
    for r in rows:
        print(f"  f{r['fold']} testSq mean={r['test_squat']['mean']['b']:.3f} maxconf={r['test_squat']['maxconf']['b']:.3f} picked={r['picked_on_val']} -> {r['picked_test_b']:.3f} (mean would be {r['test_squat']['mean']['b']:.3f})")
# paired bootstrap for mean vs maxconf, pooled squat test trials (modea)
diffs=[]; pooled=[]
for F in range(5):
    p3=load('modea',F)[:,:,5:7]
    sel=TE[F][wrong[TE[F]]&(ex[TE[F]]==0)]
    y=ec[sel]-1; pw=p3[sel]
    r=rules(pw)
    pooled.append((y,r['mean'],r['maxconf']))
y=np.concatenate([p[0] for p in pooled]); a=np.concatenate([p[1] for p in pooled]); b=np.concatenate([p[2] for p in pooled])
rng=np.random.default_rng(0); d=[]
for _ in range(2000):
    i=rng.integers(0,len(y),len(y))
    d.append(bacc(y[i],b[i])-bacc(y[i],a[i]))
d=np.array(d)
print('pooled squat n',len(y),'mean',bacc(y,a),'maxconf',bacc(y,b),'diff %.3f CI [%.3f, %.3f]'%(bacc(y,b)-bacc(y,a),np.percentile(d,2.5),np.percentile(d,97.5)))
