# WHAT IT DOES: Export per-window and per-trial predictions for one port4 fold-run. Same columns as /downloads/exp/export_preds.py, but reads the port4 work directory and writes into /downloads/exp/preds4 so nothing from the old-rule se
# FILE: evaluation/export_preds4.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""Export per-window and per-trial predictions for one port4 fold-run.

Same columns as /downloads/exp/export_preds.py, but reads the port4 work directory and writes
into /downloads/exp/preds4 so nothing from the old-rule set is touched.
"""
import csv, json, pathlib, sys
import numpy as np

WORK = pathlib.Path('/downloads/exp/port4work')
PACK = pathlib.Path('/downloads/exp/port/pack')
SPLITS = pathlib.Path('/downloads/exp/splits')
OUT = pathlib.Path('/downloads/exp/preds4')
OUT.mkdir(exist_ok=True)


def export(cfg, F, seed):
    which = 'loo' if cfg == 'loo' else 'base'
    suf = '' if seed == 1 else f'_s{seed}'
    inf = WORK / f'infer4_f{F}_{cfg}{suf}.npz'
    if not inf.exists():
        print(f'missing {inf.name}')
        return 1
    z = np.load(inf)
    probs = z['probs']
    done = int(z['done'])
    tids = [str(t) for t in np.load(PACK / f'tids_{which}.npy', allow_pickle=True)]
    n = len(tids)
    assert done == n * 4, f'incomplete {done}/{n * 4}'
    split = json.load(open(SPLITS / f'subject_independent_fold{F}.json'))
    role = {}
    for k in ('train', 'inner_val', 'test'):
        for t in split[k]:
            role[t] = k
    P = probs.reshape(n, 4, 16)
    tag = f'{cfg}_s{seed}_f{F}'
    wcols = ['fold', 'arm', 'seed', 'trial', 'participant', 'exercise', 'eclass', 'split', 'window',
             'p_wrong', 'p_correct_flat', 'pE1', 'pE2', 'pred_wrong', 'pred_wrong_flat', 'pred_L3']
    with open(OUT / f'preds4_window_{tag}.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(wcols)
        for i, t in enumerate(tids):
            lab = int(t.split('/')[1]); ex, ec = lab // 3, lab % 3
            subj = t.split('/')[0]
            for k in range(4):
                p = P[i, k]
                pw = float(p[3:5][1])
                pf = float(p[7:16][[0, 3, 6]].sum())
                w.writerow([F, cfg, seed, t, subj, ex, ec, role.get(t, '?'), k,
                            round(pw, 6), round(pf, 6), round(float(p[5]), 6), round(float(p[6]), 6),
                            int(pw >= 0.5), int(pf < 0.5), int(np.argmax(p[5:7]))])
    tcols = ['fold', 'arm', 'seed', 'trial', 'participant', 'exercise', 'eclass', 'split',
             'p_wrong', 'p_correct_flat', 'pE1', 'pE2', 'pred_wrong', 'pred_wrong_flat', 'pred_L3',
             'pw_w0', 'pw_w1', 'pw_w2', 'pw_w3']
    M = P.mean(1)
    with open(OUT / f'preds4_trial_{tag}.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(tcols)
        for i, t in enumerate(tids):
            lab = int(t.split('/')[1]); ex, ec = lab // 3, lab % 3
            p = M[i]
            pw = float(p[3:5][1]); pf = float(p[7:16][[0, 3, 6]].sum())
            w.writerow([F, cfg, seed, t, t.split('/')[0], ex, ec, role.get(t, '?'),
                        round(pw, 6), round(pf, 6), round(float(p[5]), 6), round(float(p[6]), 6),
                        int(pw >= 0.5), int(pf < 0.5), int(np.argmax(p[5:7]))] +
                       [round(float(P[i, k, 3:5][1]), 6) for k in range(4)])
    print(f'exported {tag}: {n} trials, {n * 4} windows')
    return 0


if __name__ == '__main__':
    sys.exit(export(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])))
