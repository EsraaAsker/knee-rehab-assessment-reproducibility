# WHAT IT DOES: Two code paths for the participant-identity probe on the Mode A archive run. Path A = the paper's definition (Section 3, the identity-probe paragraph, and eval_port.py metrics()): StandardScaler and PCA(50) fitted once o
# FILE: evaluation/probe_paths.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""Two code paths for the participant-identity probe on the Mode A archive run.

Path A = the paper's definition (Section 3, the identity-probe paragraph, and eval_port.py
         metrics()): StandardScaler and PCA(50) fitted once on the whole trial-embedding matrix
         of all 2,084 trials, then five stratified trial-level splits over the 31 identities,
         multinomial logistic regression, mean plain accuracy. This is what Table 13 reports.

Path B = core.py identity_analysis()['probe_all'] (the XAI level-3 note): identical probe and
         identical splits, but the StandardScaler and the PCA are fitted on the fold's training
         and inner-validation trials only.

Prints per fold and the mean with the sample SD across folds for both, on Mode A.
"""
import json, pathlib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

W = pathlib.Path('/downloads/exp/port')
D = pathlib.Path('/downloads')
S = pathlib.Path('/downloads/exp/splits')
tids = [str(t) for t in np.load(W / 'pack' / 'tids_base.npy', allow_pickle=True)]
subj = np.array([int(t.split('/')[0].split('_')[1]) for t in tids])
pos = {t: i for i, t in enumerate(tids)}


def probe(P):
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    yp = cross_val_predict(LogisticRegression(max_iter=2000), P, subj, cv=cv)
    return float(accuracy_score(subj, yp))


A, B = [], []
for F in range(5):
    z = np.load(D / f'infer_f{F}_modea.npz')
    X = z['emb'].reshape(len(tids), 4, -1).mean(1)
    sp = json.load(open(S / f'subject_independent_fold{F}.json'))
    trall = np.array([pos[t] for t in sp['train'] + sp['inner_val']])
    # Path A: fit scaler and PCA on the whole matrix
    Za = StandardScaler().fit_transform(X)
    Pa = PCA(n_components=min(50, Za.shape[1]), random_state=0).fit_transform(Za)
    # Path B: fit scaler and PCA on train+inner_val only
    sc = StandardScaler().fit(X[trall]); Zb = sc.transform(X)
    Pb = PCA(n_components=min(50, Zb.shape[1]), random_state=0).fit(Zb[trall]).transform(Zb)
    a, b = probe(Pa), probe(Pb)
    A.append(a); B.append(b)
    print(f'fold {F}:  A(paper, whole-matrix PCA) {a:.4f}   B(train-fitted PCA) {b:.4f}')

for nm, v in (('A paper definition', A), ('B train-fitted', B)):
    v = np.array(v) * 100
    print(f'{nm:22s} mean {v.mean():.2f}  SD {v.std(ddof=1):.2f}  per fold {[round(float(x),2) for x in v]}')
