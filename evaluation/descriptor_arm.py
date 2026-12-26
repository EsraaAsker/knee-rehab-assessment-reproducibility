# WHAT IT DOES: Descriptor arm on the SAME derived channels the neural arm consumes. Features per window (the cache's 54 channels = 9 IMUs x [gravity projection xyz, turn rate xyz]): per channel: mean, sd, min, max, range -> 5 x 54 = 27
# FILE: evaluation/descriptor_arm.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""Descriptor arm on the SAME derived channels the neural arm consumes.

Features per window (the cache's 54 channels = 9 IMUs x [gravity projection xyz, turn rate xyz]):
  per channel: mean, sd, min, max, range                     -> 5 x 54 = 270
  per IMU: p90 of turn-rate magnitude                        -> 9
  per IMU pair (36): correlation of turn-rate magnitude      -> 36
Total 315. No scaling, no selection, no resampling beyond what the cache already did.
Estimator: ExtraTreesClassifier(n_estimators=500, random_state=0), argmax, one model per fold.
Folds: leave-one-subject-out, identical to the neural arm.
Tasks: L2 correct vs error (2), flat (8: exercise x 4), L3 error type on truly-wrong windows (3).
"""
import glob, json, os, sys, time
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score

CACHE = '/downloads/gaitex_neural/cache'
OUT = '/downloads/gaitex_neural/results'


def build():
    fs = sorted(glob.glob(CACHE + '/*.npz'))
    X, y, ex, sub = [], [], [], []
    for f in fs:
        d = np.load(f, allow_pickle=True)
        ec = np.array([0 if l.endswith('_correct') else
                       (1 if l.endswith(('_toes', '_flexion')) else
                        (2 if l.endswith(('_supination', '_abduction')) else 3)) for l in d['label']], np.int64)
        X.append(d['X']); y.append(ec)
        ex.append(np.zeros(len(ec), np.int64) if str(d['exercise']) == 'rd' else np.ones(len(ec), np.int64))
        sub.append(np.array([str(d['subject'])] * len(ec)))
    X = np.concatenate(X); y = np.concatenate(y); ex = np.concatenate(ex); sub = np.concatenate(sub)
    F = []
    for w in X:                                   # w: [54, 50]
        feats = []
        for c in w:
            feats += [c.mean(), c.std(), c.min(), c.max(), c.max() - c.min()]
        mag = np.sqrt((w[3::6] ** 2 + w[4::6] ** 2 + w[5::6] ** 2))   # 9 x 50 turn-rate magnitude
        feats += list(np.percentile(mag, 90, axis=1))
        C = np.corrcoef(mag)
        feats += list(C[np.triu_indices(9, 1)])
        F.append(feats)
    F = np.nan_to_num(np.array(F, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return F, y, ex, sub


def main():
    t0 = time.time()
    F, y, ex, sub = build()
    subs = sorted(set(sub))
    print('features', F.shape, 'subjects', len(subs), flush=True)
    jl = OUT + '/descriptor_folds.jsonl'
    out = [json.loads(l) for l in open(jl)] if os.path.exists(jl) else []
    done = {r['held'] for r in out}
    for k, held in enumerate(subs):
        if held in done:
            continue
        te = sub == held
        tr = ~te
        m = ExtraTreesClassifier(n_estimators=500, random_state=0, n_jobs=1)
        m.fit(F[tr], ex[tr] * 4 + y[tr])
        pf = m.predict(F[te])
        mb = ExtraTreesClassifier(n_estimators=500, random_state=0, n_jobs=1)
        mb.fit(F[tr], (y[tr] != 0).astype(int))
        pb = mb.predict(F[te])
        wrong = y[te] != 0
        rec = dict(fold=k, held=held, n_test=int(te.sum()), n_train=int(tr.sum()),
                   flat=float(balanced_accuracy_score(ex[te] * 4 + y[te], pf)))
        pw = (pf % 4) != 0
        rec['L2_bin'] = float(balanced_accuracy_score(wrong, pb))
        rec['L2_flatc'] = float(balanced_accuracy_score(wrong, pw))
        rec['L2'] = rec['L2_bin']
        for nm, sel in (('rd', ex[te] == 0), ('rgs', ex[te] == 1)):
            if sel.sum() > 8:
                rec['L2_' + nm] = float(balanced_accuracy_score(wrong[sel], pw[sel]))
        wr = wrong
        if wr.sum() > 6:
            rec['L3'] = float(balanced_accuracy_score(y[te][wr] - 1, (pf % 4)[wr] - 1))
            rec['n_L3'] = int(wr.sum())
        for nm, sel in (('rd', ex[te] == 0), ('rgs', ex[te] == 1)):
            s2 = wr & sel
            if s2.sum() > 6:
                rec['L3_' + nm] = float(balanced_accuracy_score(y[te][s2] - 1, (pf % 4)[s2] - 1))
        out.append(rec)
        with open(jl, 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
        print(json.dumps(rec), flush=True)
    json.dump(out, open(OUT + '/descriptor_folds.json', 'w'), indent=1)
    print('----')
    for key in ('L2', 'L2_rd', 'L2_rgs', 'flat', 'L3', 'L3_rd', 'L3_rgs'):
        v = [r[key] for r in out if r.get(key) is not None]
        print('%-7s mean %6.2f  sd %5.2f  n %d' % (key, 100*np.mean(v), 100*np.std(v, ddof=1), len(v)))
    print('secs', round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
