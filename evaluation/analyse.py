# WHAT IT DOES: Summarise the PHYTMO port grid: per-fold, per-exercise, and the gain relation.
# FILE: evaluation/analyse.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""Summarise the PHYTMO port grid: per-fold, per-exercise, and the gain relation."""
import os, json, sys
import numpy as np
import pandas as pd

OUT = '/downloads/phytmo_port/results'


def load_results():
    p = os.path.join(OUT, 'results.jsonl')
    if not os.path.exists(p):
        return pd.DataFrame()
    rows = [json.loads(l) for l in open(p) if l.strip()]
    return pd.DataFrame(rows)


def preds(key):
    return np.load(os.path.join(OUT, 'preds', key + '.npz'), allow_pickle=True)


def ba(y, p):
    from sklearn.metrics import balanced_accuracy_score
    return balanced_accuracy_score(y, p.argmax(1))


def main(part=None):
    d = load_results()
    if d.empty:
        print('no results yet'); return
    if part is not None:
        d = d[d.part == part]
    d = d.sort_values(['part', 'tseed', 'fold', 'arm'])
    cols = ['part', 'tseed', 'arm', 'fold', 'n_test', 'ba_l2', 'ba_l2_SQT', 'ba_l2_KFE', 'ba_flat4', 'secs']
    print(d[cols].to_string(index=False))
    print()
    for (p, ts), g in d.groupby(['part', 'tseed']):
        piv = g.pivot_table(index='fold', columns='arm', values='ba_l2')
        if set(['base', 'zarm']).issubset(piv.columns):
            piv['gain'] = 100 * (piv['zarm'] - piv['base'])
            print('part %s tseed %s: base %.4f +/- %.4f | zarm %.4f +/- %.4f | gain %+.2f pts'
                  % (p, ts, piv.base.mean(), piv.base.std(), piv.zarm.mean(), piv.zarm.std(),
                     100 * (piv.zarm.mean() - piv.base.mean())))
            print(piv.round(4).to_string())
            r = np.corrcoef(piv.base, piv.gain)[0, 1] if len(piv) > 2 else float('nan')
            print('corr(base fold accuracy, gain) = %.3f on %d folds' % (r, len(piv)))
            print('gain by fold (pts):', np.round(piv.gain.values, 2).tolist())
            print()
    # per-exercise pooled, and squat with C01 excluded (analysis set)
    print('== per-exercise pooled over completed folds ==')
    for (p, ts, arm), g in d.groupby(['part', 'tseed', 'arm']):
        sq = g.ba_l2_SQT.dropna(); kf = g.ba_l2_KFE.dropna()
        print('part %s seed %s %-4s SQT %.4f +/- %.4f (n=%d)  KFE %.4f +/- %.4f (n=%d)'
              % (p, ts, arm, sq.mean(), sq.std(), len(sq), kf.mean(), kf.std(), len(kf)))
    print()
    print('== squat excluding C01 (recomputed from saved predictions) ==')
    for (p, ts, arm), g in d.groupby(['part', 'tseed', 'arm']):
        vals = []
        for r in g.itertuples():
            z = preds(r.key)
            m = (z['exercise'] == 'SQT') & (z['subject'] != 'C01')
            if m.sum() > 10:
                vals.append(ba(z['y'][m], z['p2'][m]))
        if vals:
            print('part %s seed %s %-4s SQT_noC01 %.4f +/- %.4f' % (p, ts, arm, np.mean(vals), np.std(vals)))


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
