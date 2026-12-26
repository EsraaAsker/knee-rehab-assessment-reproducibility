# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: experiments/experiment_12/verify.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python verify.py
#
import numpy as np, json
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
L=np.load('labels.npy'); subj=np.load('subj.npy')
ex,ec=L//3, L%3; wrong=ec!=0
for cfg in ('base','modea','w16'):
  for F in range(5):
    import os
    fn=f'/downloads/infer_f{F}_{cfg}.npz'
    if not os.path.exists(fn): continue
    z=np.load(fn); pr=z['probs']; emb=z['emb']
    assert pr.shape[0]==len(L)*4, pr.shape
    tp=pr.reshape(len(L),4,16).mean(1)
    te=np.load(f'te{F}.npy')
    p2,pE=tp[:,3:5],tp[:,5:7]
    predw2=p2[:,1]>=0.5
    wr=wrong.copy(); m=np.zeros(len(L),bool); m[te]=True
    out=dict(cfg=cfg,fold=F,n_test=int(m.sum()),
      L2=float(balanced_accuracy_score(wrong[m],predw2[m])),
      L3=float(balanced_accuracy_score(ec[wr&m]-1,pE[wr&m].argmax(1))),
      SqL3=float(balanced_accuracy_score(ec[wr&m&(ex==0)]-1,pE[wr&m&(ex==0)].argmax(1))),
      ExtL3=float(balanced_accuracy_score(ec[wr&m&(ex==1)]-1,pE[wr&m&(ex==1)].argmax(1))),
      nL3=int((wr&m).sum()))
    ref=json.load(open(f'/downloads/eval_f{F}_{cfg}.json'))
    out['ref_L2']=ref['L2']; out['ref_L3']=ref['L3']; out['ref_SqL3']=ref['SqL3']; out['ref_ExtL3']=ref['ExtL3']; out['ref_nL3']=ref['n_L3']
    print(json.dumps({k:(round(v,4) if isinstance(v,float) else v) for k,v in out.items()}))
