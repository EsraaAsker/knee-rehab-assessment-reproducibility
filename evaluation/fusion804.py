# WHAT IT DOES: Trial-level fusion: the base arm's trial embedding concatenated with the 804 descriptor export, one ExtraTrees per fold. Also ExtraTrees on the embedding alone, for the record. Descriptor export: /tmp/ft.csv = features_t
# FILE: evaluation/fusion804.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""Trial-level fusion: the base arm's trial embedding concatenated with the 804 descriptor
export, one ExtraTrees per fold. Also ExtraTrees on the embedding alone, for the record.

Descriptor export: /tmp/ft.csv = features_trial.csv.gz.part00+part01 from Drive account
asraskr111@gmail.com (2,084 trials x 804). Reproduces the note's descriptor row (see
repro804_pertask.py).
Embeddings: /downloads/exp/port4work/infer4_f<F>_base[_s<S>].npz, window embeddings from the
selected-epoch checkpoint of each new-rule base-arm fold-run; trial embedding = mean of the
trial's four windows.

Protocol identical to the descriptor row: ExtraTreesClassifier(500, random_state=0), one model
per task, trained on all non-test rows of the fold (train + inner_val), scored on the fold's
test rows. Tasks: L2 2-class correct-vs-wrong, L3 2-class error type on truly-wrong trials,
L1 3-class exercise, flat 9-class.

Incremental: writes /downloads/exp/fusion804_rows.json after every (fold, seed) so a killed
slice resumes.
"""
import csv, json, os, sys
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, accuracy_score

sys.path.insert(0, '/downloads/exp/code')
from port4 import indices

OUT = '/downloads/exp/fusion804_rows.json'
ROWS = json.load(open(OUT)) if os.path.exists(OUT) else {}
SEEDS = (1, 2, 3)


def tid(s):
    a = s.split('/')
    return 'S%s_L%s_T%s' % (a[0].split('_')[1], a[1], a[2].split('_')[1])


# ---- descriptors, aligned to the pack's trial order ----
rows = list(csv.DictReader(open('/tmp/ft.csv')))
dcols = [c for c in rows[0] if c not in ('trial_id', 'subject', 'label', 'fold')]
dmap = {r['trial_id']: i for i, r in enumerate(rows)}
D = np.array([[float(r[c]) for c in dcols] for r in rows], np.float32)

labels, tids, tr, va, te = indices('base')
order = [dmap[tid(t)] for t in tids]          # raises if any trial id is missing
D = D[order]
lab_desc = np.array([int(rows[i]['label']) for i in order])
assert (lab_desc == labels).all(), 'label mismatch between descriptor export and pack'
print('descriptors', D.shape, 'labels agree', flush=True)


def et():
    return ExtraTreesClassifier(n_estimators=500, random_state=0, n_jobs=4)


def score(X, f, mask_te):
    y = labels
    yt = y[mask_te]
    wrong = (yt % 3) != 0
    trn = ~mask_te
    r = {}
    m2 = et().fit(X[trn], (y[trn] % 3 != 0).astype(int))
    p2 = m2.predict(X[mask_te])
    r['L2'] = float(balanced_accuracy_score(wrong, p2))
    wr = (y[trn] % 3) != 0
    m3 = et().fit(X[trn][wr], (y[trn][wr] % 3) - 1)
    p3 = m3.predict(X[mask_te][wrong])
    ye = (yt[wrong] % 3) - 1
    r['L3'] = float(balanced_accuracy_score(ye, p3))
    for name, code in (('SqL3', 0), ('ExtL3', 1)):
        k = (yt[wrong] // 3) == code
        r[name] = float(balanced_accuracy_score(ye[k], p3[k]))
    m1 = et().fit(X[trn], y[trn] // 3)
    r['L1'] = float(accuracy_score(yt // 3, m1.predict(X[mask_te])))
    m9 = et().fit(X[trn], y[trn])
    p9 = m9.predict(X[mask_te])
    r['flat'] = float(accuracy_score(yt, p9))
    r['flat_ba'] = float(balanced_accuracy_score(yt, p9))
    return r


for f in range(5):
    sp = json.load(open('/downloads/exp/splits/subject_independent_fold%d.json' % f))
    te_subs = set(t.split('/')[0].split('_')[1] for t in sp['test'])
    mask_te = np.array([t.split('/')[0].split('_')[1] in te_subs for t in tids])
    for s in SEEDS:
        for kind in ('embed', 'fusion'):
            key = 'f%d_s%d_%s' % (f, s, kind)
            if key in ROWS:
                continue
            z = np.load('/downloads/exp/port4work/infer4_f%d_base%s.npz'
                        % (f, '' if s == 1 else '_s%d' % s))
            emb = z['emb'].reshape(-1, 4, z['emb'].shape[1]).mean(1)   # trial = mean of 4 windows
            X = emb if kind == 'embed' else np.hstack([emb, D])
            ROWS[key] = score(X, f, mask_te)
            json.dump(ROWS, open(OUT, 'w'), indent=1)
            print(key, {k: round(v, 4) for k, v in ROWS[key].items()}, flush=True)

# summary: mean of five fold means, SD across seeds, per fold
for kind in ('embed', 'fusion'):
    print('\n==', kind)
    for k in ('L2', 'L3', 'SqL3', 'ExtL3', 'L1', 'flat'):
        per_seed = []
        for s in SEEDS:
            vals = [ROWS['f%d_s%d_%s' % (f, s, kind)][k] * 100 for f in range(5)]
            per_seed.append(np.mean(vals))
        print('%5s seed means %s  mean %.2f sd %.2f' % (
            k, ' '.join('%.2f' % v for v in per_seed), np.mean(per_seed), np.std(per_seed, ddof=1)))
