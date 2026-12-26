# WHAT IT DOES: Exercise probe on the merged shared representation (the shortcut check). With one binary correct/wrong label over datasets whose exercise vocabularies do not overlap, a model can score by recognising WHICH EXERCISE it is
# FILE: evaluation/exercise_probe.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: /downloads/release/probe_exercise.json
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""Exercise probe on the merged shared representation (the shortcut check).

With one binary correct/wrong label over datasets whose exercise vocabularies do not
overlap, a model can score by recognising WHICH EXERCISE it is looking at rather than
whether it was executed correctly. This probe measures how much exercise identity the
merged features carry.

Design: features are the same 192 pooled features the descriptor baseline uses. Target is
the exercise (Squat, Extension, Gait, rd, rgs). Evaluation is subject-disjoint over the
union of both datasets' subjects (5 folds, seed 1), so a score cannot come from
recognising a person. Chance = 1/5 = 0.20.
"""
import glob, json, os
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score


def load(cache, dataset):
    X, subj, ex = [], [], []
    for f in sorted(glob.glob(os.path.join(cache, '*.npz'))):
        z = np.load(f, allow_pickle=True)
        W = z['X']
        feats = []
        for k in range(W.shape[0]):
            feats.append(W[k].mean(axis=1)); feats.append(W[k].std(axis=1))
        X.append(np.concatenate(feats)); subj.append(str(z['subject'])); ex.append(str(z['exercise']))
    return np.array(X), np.array(subj), np.array(ex)


def main():
    X1, s1, e1 = load('/downloads/release/cache_kneepad', 'kneepad')
    X2, s2, e2 = load('/downloads/release/cache_gaitex', 'gaitex')
    X = np.vstack([X1, X2]); subj = np.concatenate([s1, s2]); ex = np.concatenate([e1, e2])
    subj = np.array(['kp:' + s if i < len(s1) else 'gx:' + s for i, s in enumerate(subj)])
    classes = sorted(set(ex))
    cls = np.array([classes.index(x) for x in ex])
    print('windows', X.shape, 'classes', classes, flush=True)
    subs = sorted(set(subj))
    rs = np.random.RandomState(1); perm = rs.permutation(len(subs))
    rows = []
    for k in range(5):
        held = [subs[i] for i in perm[k::5]]
        te = np.isin(subj, held)
        if te.sum() == 0:
            continue
        clf = ExtraTreesClassifier(n_estimators=300, random_state=0, n_jobs=1)
        clf.fit(X[~te], cls[~te]); p = clf.predict(X[te])
        rows.append(dict(fold=k, n_test=int(te.sum()), ba=round(float(balanced_accuracy_score(cls[te], p)), 4)))
        print(rows[-1], flush=True)
    bas = [r['ba'] for r in rows]
    out = dict(target='exercise identity', classes=classes, chance=round(1 / len(classes), 3),
               features='192 pooled features, same as the descriptor baseline',
               folds=len(rows), ba_mean=round(float(np.mean(bas)), 4),
               ba_sd=round(float(np.std(bas, ddof=1)), 4) if len(bas) > 1 else None, per_fold=rows)
    json.dump(out, open('/downloads/release/probe_exercise.json', 'w'), indent=1)
    print('RESULT', json.dumps({k: v for k, v in out.items() if k != 'per_fold'}))


if __name__ == '__main__':
    main()
