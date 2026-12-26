# WHAT IT DOES: Reproduce the KneE-PAD 804-descriptor ExtraTrees result from her own trial-level export. Input: /tmp/ft.csv (concatenated features_trial.csv.gz parts, 2084 rows x 804 features + trial_id, subject, label, fold). Source: D
# FILE: evaluation/repro804.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""Reproduce the KneE-PAD 804-descriptor ExtraTrees result from her own trial-level export.

Input: /tmp/ft.csv (concatenated features_trial.csv.gz parts, 2084 rows x 804 features
       + trial_id, subject, label, fold). Source: Drive account asraskr111@gmail.com,
       features_trial.csv.gz.part00 (1v-X066n5eF4jZGQIsGDwCcohU66_j4ja) and .part01
       (1L2cY5I59R8BjzRrLAwKR2LNjjeUs9AL8), builder build_v2_features_fixed.py.

Estimator and rule per /downloads/gaitex_results_kneepad_extratrees.md:
  ExtraTreesClassifier(n_estimators=500, random_state=0), argmax, one model per fold,
  trained on the fold's train subjects only (inner_val subjects excluded from training).

Label encoding (same as port2.py line 184): 9 labels = exercise x {correct, err1, err2}
  L1  = labels // 3            (3-class exercise accuracy)
  L2  = labels % 3 != 0        (2-class correct-vs-wrong, balanced accuracy)
  L3  = labels % 3 - 1 on truly-wrong trials (2-class error type, balanced accuracy)
  SqL3 / ExtL3 = L3 restricted to exercise 0 / exercise 1
  flat = 9-way accuracy
"""
import csv, json
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score

SPLITS = '/downloads/exp/splits/subject_independent_fold%d.json'
OUT = '/downloads/exp/repro804.json'

rows = list(csv.DictReader(open('/tmp/ft.csv')))
cols = [c for c in rows[0] if c not in ('trial_id', 'subject', 'label', 'fold')]
assert len(cols) == 804, len(cols)
X = np.array([[float(r[c]) for c in cols] for r in rows], np.float32)
y = np.array([int(r['label']) for r in rows], np.int64)
sub = np.array([r['subject'] for r in rows])
fold = np.array([int(r['fold']) for r in rows])
print('X', X.shape, 'labels', len(set(y.tolist())), 'subjects', len(set(sub.tolist())))


def tid_to_key(s):
    # 'Subject_15/0/Trial_1' -> ('15', '0', '1')
    a = s.split('/')
    return (a[0].split('_')[1], a[1], a[2].split('_')[1])


res = {}
for f in range(5):
    sp = json.load(open(SPLITS % f))
    te_subs = set(tid_to_key(t)[0] for t in sp['test'])
    iv_subs = set(tid_to_key(t)[0] for t in sp['inner_val'])
    te = np.isin(sub, sorted(te_subs))
    tr = ~np.isin(sub, sorted(te_subs | iv_subs))
    m = ExtraTreesClassifier(n_estimators=500, random_state=0, n_jobs=4)
    m.fit(X[tr], y[tr])
    p9 = m.predict(X[te])
    yt = y[te]
    wrong = (yt % 3) != 0
    pw = (p9 % 3) != 0
    ex = yt // 3
    r = dict(fold=f, n_test=int(te.sum()), n_train=int(tr.sum()),
             L2=float(balanced_accuracy_score(wrong, pw)),
             L1=float((p9 // 3 == ex).mean()),
             flat=float((p9 == yt).mean()))
    pe = p9[wrong] % 3 - 1
    ye = yt[wrong] % 3 - 1
    r['L3'] = float(balanced_accuracy_score(ye, pe))
    for name, code in (('SqL3', 0), ('ExtL3', 1)):
        k = (yt[wrong] // 3) == code
        r[name] = float(balanced_accuracy_score(ye[k], pe[k]))
    res[f] = r
    print(json.dumps(r), flush=True)

keys = ['L2', 'L3', 'SqL3', 'ExtL3', 'L1', 'flat']
summ = {k: dict(mean=float(np.mean([res[f][k] for f in res])),
                sd=float(np.std([res[f][k] for f in res], ddof=1))) for k in keys}
print(json.dumps(summ, indent=1))
json.dump(dict(per_fold=res, summary=summ), open(OUT, 'w'), indent=1)
