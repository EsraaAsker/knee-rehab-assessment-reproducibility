# WHAT IT DOES: Variant: one ExtraTrees per task (separate L2 2-class, L3 2-class on wrong trials only, L1 3-class, flat 9-class), same folds and estimator. Tests whether this reproduces the note's 0.7174 / 0.8433 / 0.9997 / 0.6503.
# FILE: evaluation/repro804_pertask.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""Variant: one ExtraTrees per task (separate L2 2-class, L3 2-class on wrong trials only,
L1 3-class, flat 9-class), same folds and estimator. Tests whether this reproduces the
note's 0.7174 / 0.8433 / 0.9997 / 0.6503."""
import csv, json
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, accuracy_score

rows = list(csv.DictReader(open('/tmp/ft.csv')))
cols = [c for c in rows[0] if c not in ('trial_id', 'subject', 'label', 'fold')]
X = np.array([[float(r[c]) for c in cols] for r in rows], np.float32)
y = np.array([int(r['label']) for r in rows], np.int64)
sub = np.array([r['subject'] for r in rows])
foldcol = np.array([int(r['fold']) for r in rows])


def key(s):
    a = s.split('/'); return a[0].split('_')[1]


def et(): return ExtraTreesClassifier(n_estimators=500, random_state=0, n_jobs=4)


for mode in ('csvfold', 'splits'):
    out = {}
    for f in range(5):
        if mode == 'csvfold':
            te = foldcol == f; tr = ~te
        else:
            sp = json.load(open('/downloads/exp/splits/subject_independent_fold%d.json' % f))
            ts = set(key(t) for t in sp['test']); iv = set(key(t) for t in sp['inner_val'])
            te = np.isin(sub, sorted(ts)); tr = ~np.isin(sub, sorted(ts | iv))
        yt = y[te]
        wrong = (yt % 3) != 0
        r = {}
        # L2: separate 2-class model
        m2 = et().fit(X[tr], (y[tr] % 3 != 0).astype(int))
        p2 = m2.predict(X[te])
        r['L2_ba'] = balanced_accuracy_score(wrong, p2); r['L2_acc'] = accuracy_score(wrong, p2)
        # L3: separate model trained on wrong trials only, 2-class error type
        wr = (y[tr] % 3) != 0
        m3 = et().fit(X[tr][wr], (y[tr][wr] % 3) - 1)
        p3 = m3.predict(X[te][wrong])
        ye = (yt[wrong] % 3) - 1
        r['L3_ba'] = balanced_accuracy_score(ye, p3); r['L3_acc'] = accuracy_score(ye, p3)
        for name, code in (('SqL3', 0), ('ExtL3', 1)):
            k = (yt[wrong] // 3) == code
            r[name] = balanced_accuracy_score(ye[k], p3[k])
        # L1 and flat
        m1 = et().fit(X[tr], y[tr] // 3); p1 = m1.predict(X[te])
        r['L1_acc'] = accuracy_score(yt // 3, p1)
        m9 = et().fit(X[tr], y[tr]); p9 = m9.predict(X[te])
        r['flat_acc'] = accuracy_score(yt, p9); r['flat_ba'] = balanced_accuracy_score(yt, p9)
        out[f] = r
        print(mode, f, {k: round(v, 4) for k, v in r.items()}, flush=True)
    print(mode, 'MEAN', {k: (round(float(np.mean([out[f][k] for f in out])), 4),
                              round(float(np.std([out[f][k] for f in out], ddof=1)), 4))
                          for k in out[0]}, flush=True)
    json.dump(out, open('/downloads/exp/repro804_pertask_%s.json' % mode, 'w'), indent=1)
