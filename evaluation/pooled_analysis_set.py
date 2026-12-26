# WHAT IT DOES: Pooled L2 balanced accuracy per fold, with C01's squat windows excluded. Pooled = both exercises in one balanced-accuracy computation over the fold's held-out windows, after dropping C01's squat windows. Mean and sd are 
# FILE: evaluation/pooled_analysis_set.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""Pooled L2 balanced accuracy per fold, with C01's squat windows excluded.

Pooled = both exercises in one balanced-accuracy computation over the fold's
held-out windows, after dropping C01's squat windows.  Mean and sd are across
the five folds.  Computed from the saved per-window predictions, so no retraining.
"""
import os, json, sys
import numpy as np
from sklearn.metrics import balanced_accuracy_score

OUT = '/downloads/phytmo_port/results'


def rows():
    p = os.path.join(OUT, 'results.jsonl')
    return [json.loads(l) for l in open(p) if l.strip()]


def pooled(part, arm, tseed=None):
    out = []
    for r in rows():
        if r['part'] != part or r['arm'] != arm:
            continue
        if tseed is not None and r['tseed'] != tseed:
            continue
        z = np.load(os.path.join(OUT, 'preds', r['key'] + '.npz'), allow_pickle=True)
        y, p2, sub, ex = z['y'], z['p2'], z['subject'], z['exercise']
        keep = ~((sub == 'C01') & (ex == 'SQT'))
        out.append((r['fold'], balanced_accuracy_score(y[keep], p2[keep].argmax(1)),
                    balanced_accuracy_score(y, p2.argmax(1)), int(keep.sum()), int((~keep).sum())))
    out.sort()
    return out


def show(part, tseed):
    print('=== part %d, training seed %d ===' % (part, tseed))
    res = {}
    for arm in ('base', 'zarm'):
        r = pooled(part, arm, tseed)
        if not r:
            continue
        ex = [x[1] for x in r]
        inc = [x[2] for x in r]
        res[arm] = (np.mean(ex), np.std(ex), np.mean(inc), np.std(inc))
        print('%-4s C01-excluded pooled: %.4f +/- %.4f | C01-included pooled: %.4f +/- %.4f'
              % (arm, np.mean(ex), np.std(ex), np.mean(inc), np.std(inc)))
        print('     per fold excluded:', [round(v, 4) for v in ex],
              ' windows dropped per fold:', [x[4] for x in r])
    if 'base' in res and 'zarm' in res:
        print('gain on the C01-excluded pooled set: %+.2f pts | on the C01-included set: %+.2f pts'
              % (100 * (res['zarm'][0] - res['base'][0]), 100 * (res['zarm'][2] - res['base'][2])))
        g = [100 * (z[1] - b[1]) for b, z in zip(pooled(part, 'base', tseed), pooled(part, 'zarm', tseed))]
        print('gain by fold (excluded):', [round(v, 2) for v in g])


if __name__ == '__main__':
    for part, tseed in [(1, 1), (2, 2)]:
        show(part, tseed)
        print()
