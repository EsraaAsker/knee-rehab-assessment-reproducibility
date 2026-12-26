# WHAT IT DOES: Per-subject breakdowns from the saved merged-set predictions.
# FILE: evaluation/analyse_persubject.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: /downloads/release/analysis_persubject.json
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""Per-subject breakdowns from the saved merged-set predictions."""
import glob, json, os
import numpy as np
from sklearn.metrics import balanced_accuracy_score

RUNS = '/downloads/release/merged_runs/preds'


def main():
    out = {}
    for f in sorted(glob.glob(os.path.join(RUNS, '*.npz'))):
        name = os.path.basename(f)[:-4]
        d = np.load(f, allow_pickle=True)
        p, y, sub = d['p'].argmax(1), d['y'], d['subject']
        rows = {}
        for s in sorted(set(sub)):
            m = sub == s
            rows[s] = dict(n=int(m.sum()),
                           ba=round(float(balanced_accuracy_score(y[m], p[m])), 4)
                           if len(set(y[m])) > 1 else None,
                           wrong_rate=round(float(y[m].mean()), 3))
        out[name] = rows
    json.dump(out, open('/downloads/release/analysis_persubject.json', 'w'), indent=1)
    for name, rows in out.items():
        v = [r['ba'] for r in rows.values() if r['ba'] is not None]
        if v:
            print('%-10s subjects %2d  per-subject BA mean %.3f  sd %.3f  min %.3f  max %.3f'
                  % (name, len(v), np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0, min(v), max(v)))


if __name__ == '__main__':
    main()
