# WHAT IT DOES: Fixed-hyperparameter ExtraTrees L2 baseline on the FIXED M1 feature cache, over the split files in cv/splits/. No tuning, no test-set selection: hyperparameters are pre-specified. Usage: python cv/eval_features_cv.py --c
# FILE: evaluation/her_own_eval_features_cv.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: python her_own_eval_features_cv.py CACHE OUT SPLITS TREES
#
"""Fixed-hyperparameter ExtraTrees L2 baseline on the FIXED M1 feature cache, over the split files in cv/splits/.
No tuning, no test-set selection: hyperparameters are pre-specified. Usage:
  python cv/eval_features_cv.py --cache <features_m1.npz> [--splits cv/splits] [--out cv/features_cv_results.json]"""
import argparse, json, glob, numpy as np
from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score as BA
ap=argparse.ArgumentParser(); ap.add_argument('--cache',required=True); ap.add_argument('--splits',default='cv/splits'); ap.add_argument('--out',default='cv/features_cv_results.json'); ap.add_argument('--trees',type=int,default=500); a=ap.parse_args()
z=np.load(a.cache,allow_pickle=True); X,y,tids=z['X'],z['y'],z['tids'].astype(str); pos={t:i for i,t in enumerate(tids)}; yw=(y%3!=0).astype(int); res={}
for f in sorted(glob.glob(f'{a.splits}/*.json')):
    s=json.load(open(f)); tr=np.array([pos[t] for t in s['train'] if t in pos]); te=np.array([pos[t] for t in s['test'] if t in pos])
    assert not set(tids[tr])&set(tids[te])
    et=ExtraTreesClassifier(n_estimators=a.trees,class_weight='balanced',max_features='sqrt',random_state=0,n_jobs=-1).fit(X[tr],yw[tr])
    p=et.predict_proba(X[te])[:,1]>.5; sq=y[te]<3
    res[Path(f).stem]={'n_test':int(len(te)),'L2_BA':float(BA(yw[te],p)),'L2_BA_squat_only':float(BA(yw[te][sq],p[sq])) if len(set(yw[te][sq]))>1 else None}
    print(Path(f).stem,res[Path(f).stem])
for grp in ('subject_independent','subject_dependent'):
    v=[r['L2_BA'] for k,r in res.items() if k.startswith(grp)]
    if v: res[f'{grp}_summary']={'mean':float(np.mean(v)),'std':float(np.std(v,ddof=1)) if len(v)>1 else None,'n_splits':len(v)}; print(grp,res[f'{grp}_summary'])
json.dump(res,open(a.out,'w'),indent=1)
