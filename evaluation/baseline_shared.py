# WHAT IT DOES: Descriptor baseline on the merged shared representation, subject-disjoint. Purpose: give the cross-dataset cells something comparable to sit against on the SAME 24-channel representation, without her network. Features ar
# FILE: evaluation/baseline_shared.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""Descriptor baseline on the merged shared representation, subject-disjoint.

Purpose: give the cross-dataset cells something comparable to sit against on the SAME
24-channel representation, without her network. Features are deliberately simple and
identical for both datasets: per sub-window, per channel, mean and standard deviation
(24 x 4 x 2 = 192 features). ExtraTrees, one model per fold, balanced accuracy (macro
recall), mean +/- SD across folds.

Usage: python3 baseline_shared.py <kneepad|gaitex> [n_trees]
"""
import glob, json, os, sys
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, recall_score


def load(cache, dataset):
    X, y, subj, ex = [], [], [], []
    for f in sorted(glob.glob(os.path.join(cache, '*.npz'))):
        z = np.load(f, allow_pickle=True)
        W = z['X']                                   # [4, C, T]
        feats = []
        for k in range(W.shape[0]):
            feats.append(W[k].mean(axis=1))
            feats.append(W[k].std(axis=1))
        X.append(np.concatenate(feats))
        y.append(int(z['wrong'][0]))
        subj.append(str(z['subject']))
        ex.append(str(z['exercise']))
    return np.array(X), np.array(y), np.array(subj), np.array(ex)


def main():
    dataset = sys.argv[1]
    n_trees = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    cache = '/downloads/release/cache_%s' % dataset
    X, y, subj, ex = load(cache, dataset)
    print(dataset, 'windows', X.shape, 'wrong rate %.3f' % y.mean(), flush=True)
    folds = json.load(open('/downloads/release/splits_%s.json' % dataset))['folds']
    rows = []
    for f in folds:
        te = np.isin(subj, f['test_subjects'])
        if te.sum() == 0 or len(set(y[te])) < 2:
            print('fold', f['fold'], 'skipped', flush=True); continue
        clf = ExtraTreesClassifier(n_estimators=n_trees, random_state=0, n_jobs=1)
        clf.fit(X[~te], y[~te])
        p = clf.predict(X[te])
        ba = balanced_accuracy_score(y[te], p)
        rec = recall_score(y[te], p, average=None, labels=[0, 1])
        rows.append(dict(fold=f['fold'], n_test=int(te.sum()), ba=round(float(ba), 4),
                         correct_recall=round(float(rec[0]), 4), wrong_recall=round(float(rec[1]), 4)))
        print(rows[-1], flush=True)
    bas = [r['ba'] for r in rows]
    out = dict(dataset=dataset, representation='merged shared, 24 channels (gravity 3 + turn rate 3, 4 sensors)',
               features='per sub-window per channel mean and std, 192 features',
               estimator='ExtraTrees %d, random_state 0' % n_trees,
               folds=len(rows), ba_mean=round(float(np.mean(bas)), 4),
               ba_sd=round(float(np.std(bas, ddof=1)), 4) if len(bas) > 1 else None,
               per_fold=rows)
    json.dump(out, open('/downloads/release/baseline_%s.json' % dataset, 'w'), indent=1)
    print('RESULT', json.dumps({k: v for k, v in out.items() if k != 'per_fold'}))


if __name__ == '__main__':
    main()
