# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: evaluation/neural_table8_temperature_partial.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
import csv, hashlib, json, os, pathlib
import numpy as np
from scipy.optimize import minimize_scalar

W = pathlib.Path('/home/ubuntu/port')
S = pathlib.Path('/home/ubuntu/run_full_work/run_full/cv/splits')
COV = (.5,.7,.8,.9,1.)
C = [0,3,6]

def scale(lp, T):
    q = np.exp(lp/T - (lp/T).max(axis=-1, keepdims=True))
    return q / q.sum(axis=-1, keepdims=True)

def logp(p):
    return np.log(np.clip(p.astype(np.float64), np.finfo(np.float64).tiny, 1))

def fit(samples):
    lp = np.concatenate([x[0] for x in samples]); y = np.concatenate([x[1] for x in samples])
    def nll(logT):
        p = scale(lp, np.exp(logT)).mean(axis=1)
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-300, 1)).mean()
    # A broad grid first guards against a local minimum of the trial-mean objective.
    g = np.linspace(-4, 4, 81); v = np.array([nll(t) for t in g]); i = int(v.argmin())
    assert 0 < i < len(g)-1, (i, v[i])
    r = minimize_scalar(nll, bounds=(g[i-1],g[i+1]),method='bounded',options={'xatol':1e-8})
    assert r.success and r.fun <= nll(0) + 1e-10
    return float(np.exp(r.x))

def ece(p, y):
    c = p.max(1); ok = p.argmax(1) == y; e = np.linspace(0,1,11)
    assert np.all((c >= 0) & (c <= 1))
    out = 0.
    for i in range(10):
        m = (c <= e[i+1]) & ((c > e[i]) if i else (c >= e[i])); n = m.sum()
        if n: out += n/len(y)*abs(ok[m].mean()-c[m].mean())
    return out

def selective(p, y):
    s = p[:, C].sum(1); ok = (s < .5) == y
    order = np.argsort(-np.maximum(s,1-s)); kept = [order[:max(1,int(round(k*len(y))))] for k in COV]
    return np.array([ok[i].mean() for i in kept]), kept

def main():
    expected = {'base':5, 'loo':5, 'w16':2}
    for arm,n in expected.items():
        which = arm if arm == 'loo' else 'base'
        tids = [str(t) for t in np.load(W/'pack'/f'tids_{which}.npy',allow_pickle=True)]
        y = np.load(W/'pack'/f'labels_{which}.npy').reshape(-1).astype(int)
        ix = {t:i for i,t in enumerate(tids)}; assert len(ix)==len(y)==2084
        rows=[]
        for f in range(n):
            path=W/f'infer_f{f}_{arm}.npz'; z=np.load(path); p=z['probs'].reshape(-1,4,16)
            assert p.shape==(len(y),4,16) and int(z['done'])==len(y)*4 and np.all(np.isfinite(p)) and np.all(p>=0)
            for h in (slice(3,5),slice(7,16)): np.testing.assert_allclose(p[:,:,h].sum(2),1,atol=1e-6,rtol=0)
            assert (p[:,:,3:5] > 0).all() and (p[:,:,7:] > 0).all()
            sp=json.loads((S/f'subject_independent_fold{f}.json').read_text()); sv={k:{t.split('/')[0] for t in sp[k]} for k in ('train','inner_val','test')}
            assert len(set.union(*sv.values()))==sum(map(len,sv.values()))
            va=np.array([ix[t] for t in sp['inner_val']]); te=np.array([ix[t] for t in sp['test']]); assert len(te)==[420,425,432,380,427][f]
            lp2=logp(p[:,:,3:5]); lp9=logp(p[:,:,7:]); y2=(y%3!=0).astype(int)
            rows.append((f,len(sv['inner_val']),len(sv['test']),len(va),len(te),(lp2[va],y2[va]),(lp9[va],y[va]),lp2[te],lp9[te],y2[te],p[te].mean(1),hashlib.sha256(path.read_bytes()).hexdigest()))
        pool2=fit([r[5] for r in rows]);pool9=fit([r[6] for r in rows]); print('POOL',arm,f'{pool2:.8f}',f'{pool9:.8f}')
        for f,sv,st,nv,nt,v2,v9,l2,l9,y2,p,sha in rows:
            t2,t9=fit([v2]),fit([v9]); pre=ece(p[:,3:5],y2); post=ece(scale(l2,t2).mean(1),y2); pe=ece(scale(l2,pool2).mean(1),y2)
            a0,k0=selective(p[:,7:],y2); a1,k1=selective(scale(l9,t9).mean(1),y2); ap,_=selective(scale(l9,pool9).mean(1),y2)
            retention=[len(set(i)-set(j)) for i,j in zip(k0,k1)]
            print('ROW',arm,f,sv,st,nv,nt,*[f'{v:.8f}' for v in (t2,t9,pre,post,pe,*a0,*a1,*ap)],*retention,sha)

if __name__=='__main__': main()
