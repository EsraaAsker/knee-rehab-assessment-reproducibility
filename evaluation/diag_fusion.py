# WHAT IT DOES: Diagnostic only, inner validation only, not a configuration and not for the paper's tables. Question: why does concatenating the 804 with the 128-dim embedding fail to keep the descriptor arm's L3 advantage? Hypothesis: 
# FILE: evaluation/diag_fusion.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""Diagnostic only, inner validation only, not a configuration and not for the paper's tables.

Question: why does concatenating the 804 with the 128-dim embedding fail to keep the descriptor
arm's L3 advantage? Hypothesis: under ExtraTrees' random split subsampling the 804 columns get a
smaller share of candidate splits in a 932-column matrix than in an 804-column matrix.

Test: duplicate the descriptor block k times (k = 1, 2, 4), which raises the descriptor share of
candidate splits without touching the estimator. Fit on the fold's train trials only, score on the
fold's inner_val trials. No held-out fold is touched.
"""
import csv, json, os, sys
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, '/downloads/exp/code')
from port4 import indices

OUT = '/downloads/exp/diag_fusion_rows.json'
ROWS = json.load(open(OUT)) if os.path.exists(OUT) else {}

rows = list(csv.DictReader(open('/tmp/ft.csv')))
dcols = [c for c in rows[0] if c not in ('trial_id', 'subject', 'label', 'fold')]
dmap = {r['trial_id']: i for i, r in enumerate(rows)}
D = np.array([[float(r[c]) for c in dcols] for r in rows], np.float32)
labels, tids, tr, va, te = indices('base')


def tid(s):
    a = s.split('/')
    return 'S%s_L%s_T%s' % (a[0].split('_')[1], a[1], a[2].split('_')[1])


order = [dmap[tid(t)] for t in tids]
D = D[order]


def et():
    return ExtraTreesClassifier(n_estimators=500, random_state=0, n_jobs=4)


for f in range(5):
    sp = json.load(open('/downloads/exp/splits/subject_independent_fold%d.json' % f))
    mva = np.array([t in set(sp['inner_val']) for t in tids])
    mtr = np.array([t in set(sp['train']) for t in tids])
    z = np.load('/downloads/exp/port4work/infer4_f%d_base.npz' % f)
    E = z['emb'].reshape(-1, 4, z['emb'].shape[1]).mean(1)
    yv = labels[mva]
    wrong = (yv % 3) != 0
    ye = (yv[wrong] % 3) - 1
    for k in (1, 2, 4):
        key = 'f%d_k%d' % (f, k)
        if key in ROWS:
            continue
        Dk = np.tile(D, (1, k))
        X = np.hstack([E, Dk])
        m2 = et().fit(X[mtr], (labels[mtr] % 3 != 0).astype(int))
        r = {'L2': float(balanced_accuracy_score(wrong, m2.predict(X[mva])))}
        wr = (labels[mtr] % 3) != 0
        m3 = et().fit(X[mtr][wr], (labels[mtr][wr] % 3) - 1)
        r['L3'] = float(balanced_accuracy_score(ye, m3.predict(X[mva][wrong])))
        ROWS[key] = r
        json.dump(ROWS, open(OUT, 'w'), indent=1)
        print(key, {a: round(b, 4) for a, b in r.items()}, flush=True)

print()
for k in (1, 2, 4):
    print('k=%d  L2 %.2f  L3 %.2f' % (k,
          np.mean([ROWS['f%d_k%d' % (f, k)]['L2'] * 100 for f in range(5)]),
          np.mean([ROWS['f%d_k%d' % (f, k)]['L3'] * 100 for f in range(5)])))
