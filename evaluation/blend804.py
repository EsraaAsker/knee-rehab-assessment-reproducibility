# WHAT IT DOES: Probability-level blend: the base arm's trial-level head probabilities averaged 50/50 with the 804-descriptor ExtraTrees probabilities. No weight tuning, same folds, same test rows. Network probs: /downloads/exp/port4wor
# FILE: evaluation/blend804.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# ENVIRONMENT: ARM
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""Probability-level blend: the base arm's trial-level head probabilities averaged 50/50 with the
804-descriptor ExtraTrees probabilities. No weight tuning, same folds, same test rows.

Network probs: /downloads/exp/port4work/infer4_f<F>_base[_s<S>].npz 'probs' (window x 16:
  cols 0-2 L1 3-class, 3-4 L2 correct-vs-wrong, 5-6 L3 error type, 7-15 flat 9-class), averaged
  over each trial's four windows (the paper's four-window mean aggregation).
Descriptor probs: ExtraTrees(500, random_state=0) on the 804, fitted per fold per task on the
  fold's non-test trials; predict_proba on the test trials.
Blend: 0.5 * p_network + 0.5 * p_descriptor, argmax.
"""
import csv, json, os, sys
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, accuracy_score

sys.path.insert(0, '/downloads/exp/code')
from port4 import indices

ARM = os.environ.get('ARM','base')
OUT = '/downloads/exp/blend804_rows_%s.json' % ARM
ROWS = json.load(open(OUT)) if os.path.exists(OUT) else {}

rows = list(csv.DictReader(open('/tmp/ft.csv')))
dcols = [c for c in rows[0] if c not in ('trial_id', 'subject', 'label', 'fold')]
dmap = {r['trial_id']: i for i, r in enumerate(rows)}
D = np.array([[float(r[c]) for c in dcols] for r in rows], np.float32)
labels, tids, tr, va, te = indices('loo' if ARM=='loo' else 'base')


def tid(s):
    a = s.split('/')
    return 'S%s_L%s_T%s' % (a[0].split('_')[1], a[1], a[2].split('_')[1])


order = [dmap[tid(t)] for t in tids]
D = D[order]
assert np.array([int(rows[i]['label']) for i in order]).tolist() == labels.tolist()


def et():
    return ExtraTreesClassifier(n_estimators=500, random_state=0, n_jobs=4)


for f in range(5):
    sp = json.load(open('/downloads/exp/splits/subject_independent_fold%d.json' % f))
    te_subs = set(t.split('/')[0].split('_')[1] for t in sp['test'])
    mte = np.array([t.split('/')[0].split('_')[1] in te_subs for t in tids])
    trn = ~mte
    yt = labels[mte]
    wrong = (yt % 3) != 0
    ye = (yt[wrong] % 3) - 1
    # descriptor probabilities, seed-independent
    wr = (labels[trn] % 3) != 0
    pD = {}
    pD['L2'] = et().fit(D[trn], (labels[trn] % 3 != 0).astype(int)).predict_proba(D[mte])
    pD['L3'] = et().fit(D[trn][wr], (labels[trn][wr] % 3) - 1).predict_proba(D[mte][wrong])
    pD['L1'] = et().fit(D[trn], labels[trn] // 3).predict_proba(D[mte])
    pD['flat'] = et().fit(D[trn], labels[trn]).predict_proba(D[mte])
    for s in (1, 2, 3):
        key = 'f%d_s%d' % (f, s)
        if key in ROWS:
            continue
        z = np.load('/downloads/exp/port4work/infer4_f%d_%s%s.npz'
                    % (f, ARM, '' if s == 1 else '_s%d' % s))
        P = z['probs'].reshape(-1, 4, 16).mean(1)      # trial-level four-window mean
        P = P[mte]   # test trials only, in the same order as D[mte]
        pN = {'L1': P[:, 0:3], 'L2': P[:, 3:5], 'L3': P[:, 5:7], 'flat': P[:, 7:16]}
        r = {}
        b = 0.5 * pN['L2'] + 0.5 * pD['L2']
        r['L2'] = float(balanced_accuracy_score(wrong, b.argmax(1)))
        r['L2_net'] = float(balanced_accuracy_score(wrong, pN['L2'].argmax(1)))
        r['L2_desc'] = float(balanced_accuracy_score(wrong, pD['L2'].argmax(1)))
        b3 = 0.5 * pN['L3'][wrong] + 0.5 * pD['L3']
        p3 = b3.argmax(1)
        r['L3'] = float(balanced_accuracy_score(ye, p3))
        for name, code in (('SqL3', 0), ('ExtL3', 1)):
            k = (yt[wrong] // 3) == code
            r[name] = float(balanced_accuracy_score(ye[k], p3[k]))
        b1 = 0.5 * pN['L1'] + 0.5 * pD['L1']
        r['L1'] = float(accuracy_score(yt // 3, b1.argmax(1)))
        b9 = 0.5 * pN['flat'] + 0.5 * pD['flat']
        r['flat'] = float(accuracy_score(yt, b9.argmax(1)))
        ROWS[key] = r
        json.dump(ROWS, open(OUT, 'w'), indent=1)
        print(key, {k: round(v, 4) for k, v in r.items()}, flush=True)

print()
for k in ('L2', 'L3', 'SqL3', 'ExtL3', 'L1', 'flat'):
    per = [np.mean([ROWS['f%d_s%d' % (f, s)][k] * 100 for f in range(5)]) for s in (1, 2, 3)]
    print('%-6s per-seed %s  mean %.2f sd %.2f' % (
        k, ', '.join('%.2f' % x for x in per), np.mean(per), np.std(per, ddof=1)))
print('components (L2): net %.2f, desc %.2f' % (
    np.mean([np.mean([ROWS['f%d_s%d' % (f, s)]['L2_net'] * 100 for f in range(5)]) for s in (1, 2, 3)]),
    np.mean([np.mean([ROWS['f%d_s%d' % (f, s)]['L2_desc'] * 100 for f in range(5)]) for s in (1, 2, 3)])))
