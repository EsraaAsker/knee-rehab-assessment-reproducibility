# WHAT IT DOES: Per-exercise and per-subject breakdowns from the saved merged-set predictions.
# FILE: evaluation/analyse_merged.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""Per-exercise and per-subject breakdowns from the saved merged-set predictions."""
import glob, json, os, sys
import numpy as np
from sklearn.metrics import balanced_accuracy_score

RUNS = '/downloads/release/merged_runs/preds'


def summarise(prefix):
    rows = []
    for f in sorted(glob.glob(os.path.join(RUNS, prefix + '*.npz'))):
        d = np.load(f, allow_pickle=True)
        p, y, ex, sub = d['p'], d['y'], d['exercise'], d['subject']
        pred = p.argmax(1)
        row = dict(run=os.path.basename(f)[:-4], n=int(len(y)),
                   ba=round(float(balanced_accuracy_score(y, pred)), 4))
        for e in sorted(set(ex)):
            m = ex == e
            if m.sum() > 10 and len(set(y[m])) > 1:
                row['ba_' + e] = round(float(balanced_accuracy_score(y[m], pred[m])), 4)
                row['n_' + e] = int(m.sum())
        rows.append(row)
    return rows


def agg(rows, keys):
    out = {}
    for k in keys:
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = dict(mean=round(float(np.mean(v)), 4),
                          sd=round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None,
                          n_folds=len(v))
    return out


if __name__ == '__main__':
    prefix = sys.argv[1]
    rows = summarise(prefix)
    keys = ['ba'] + sorted({k for r in rows for k in r if k.startswith('ba_') and k != 'ba'})
    out = dict(prefix=prefix, folds=len(rows), per_fold=rows, summary=agg(rows, keys))
    json.dump(out, open('/downloads/release/analysis_%s.json' % prefix, 'w'), indent=1)
    print(json.dumps(out['summary'], indent=1))
