# WHAT IT DOES: Regenerate the calibration and figure tables directly from the port's prediction files. python npz_export.py --work /path/to/port --splits /path/to/cv/splits --out ./tables `--work` is the directory holding infer_f<fold>
# FILE: evaluation/npz_export.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: python npz_export.py OUT SPLITS WORK
#
"""Regenerate the calibration and figure tables directly from the port's prediction files.

    python npz_export.py --work /path/to/port --splits /path/to/cv/splits --out ./tables

`--work` is the directory holding infer_f<fold>_<arm>.npz, labels_<which>.npy, tids_<which>.npy
(that is /home/ubuntu/port and its pack/ subdirectory on the run box). `--splits` holds
subject_independent_fold<F>.json. Reads only; trains nothing; writes five CSV/JSON files.

This is the same reduction as extract_from_infer_npz.py, writing files instead of printing them, and
it replaces the hand transcription in fig_data.py.
"""
import argparse, csv, json, pathlib
import numpy as np

ARMS = ('base', 'loo', 'w16')
COVS = (.5, .7, .8, .9, 1.0)


def ece_bins(conf, acc, nb=10):
    edges = np.linspace(0, 1, nb + 1); tot = 0.0; rows = []
    for i in range(nb):
        m = ((conf > edges[i]) & (conf <= edges[i + 1])) if i else ((conf >= 0) & (conf <= edges[1]))
        n = int(m.sum())
        mc = float(conf[m].mean()) if n else 0.0
        ac = float(acc[m].mean()) if n else 0.0
        rows.append((i, float(edges[i]), float(edges[i + 1]), n, mc, ac))
        if n: tot += n / len(conf) * abs(ac - mc)
    return tot, rows


def selective(conf, acc):
    order = np.argsort(-conf)
    return [float(acc[order[:max(1, int(round(c * len(conf))))]].mean()) for c in COVS]


def brier(p, t):
    Y = np.zeros_like(p); Y[np.arange(len(t)), t] = 1
    return float(((p - Y) ** 2).sum(1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--splits', required=True)
    ap.add_argument('--out', default='.')
    a = ap.parse_args()
    W = pathlib.Path(a.work); P = W / 'pack'; S = pathlib.Path(a.splits); O = pathlib.Path(a.out)
    O.mkdir(parents=True, exist_ok=True)
    cal, bins, conf_rows, part, means = [], [], [], [], {}
    for arm in ARMS:
        which = 'loo' if arm == 'loo' else 'base'
        L = np.load(P / f'labels_{which}.npy')
        T = [str(x) for x in np.load(P / f'tids_{which}.npy', allow_pickle=True)]
        ix = {t: i for i, t in enumerate(T)}
        for F in range(5):
            f = W / f'infer_f{F}_{arm}.npz'
            if not f.exists():
                print(f'{arm} fold {F}: no prediction file, skipped')
                continue
            pr = np.load(f)['probs']
            sp = json.load(open(S / f'subject_independent_fold{F}.json'))
            te = np.array([ix[t] for t in sp['test'] if t in ix])
            tp = pr.reshape(len(L), 4, 16).mean(1)   # trial level: mean of the four window distributions
            ec = L % 3
            levels = (('L1', slice(0, 3), L // 3, np.ones(len(L), bool)),
                      ('L2', slice(3, 5), (ec != 0).astype(int), np.ones(len(L), bool)),
                      ('L3', slice(5, 7), ec - 1, ec != 0))
            for lvl, sl, tt, sm in levels:
                m = sm[te]; p = tp[te][:, sl][m]; t = tt[te][m]
                c = p.max(1); acc = (p.argmax(1) == t).astype(float)
                E, rows = ece_bins(c, acc)
                cal.append([arm, F, lvl, len(t), round(E, 4), round(brier(p, t), 4)] + [round(x, 4) for x in selective(c, acc)])
                means.setdefault(f'{arm}|{lvl}', []).append((E, brier(p, t)))
                if lvl == 'L2': bins += [[arm, F] + list(r) for r in rows]
                cm = np.zeros((len(np.unique(tt)), np.unique(tt).max() + 1), int)
                np.add.at(cm, (t, p.argmax(1)), 1)
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]): conf_rows.append([arm, F, lvl, i, j, int(cm[i, j])])
            sub = np.array([int(s.split('/')[0].split('_')[1]) for s in np.array(T)[te]])
            ok = (tp[te][:, 7:16].argmax(1) == L[te])
            for s in np.unique(sub):
                part.append([arm, F, int(s), int((sub == s).sum()), round(float(ok[sub == s].mean()), 4)])
    with open(O / 'calibration_per_fold.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['arm', 'fold', 'level', 'n_trials', 'ece_10bin_equalwidth', 'brier'] + [f'sel_acc_cov{c}' for c in COVS])
        w.writerows(cal)
    with open(O / 'reliability_bins_L2.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['arm', 'fold', 'bin_index', 'bin_lower', 'bin_upper', 'n_trials', 'mean_confidence', 'empirical_accuracy'])
        w.writerows(bins)
    with open(O / 'confusion_counts.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['arm', 'fold', 'level', 'true_class', 'predicted_class', 'count'])
        w.writerows(conf_rows)
    with open(O / 'participant_accuracy.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['arm', 'fold', 'subject', 'n_test_trials', 'flat9_trial_accuracy'])
        w.writerows(part)
    json.dump({k: {'mean_ece': round(float(np.mean([x[0] for x in v])), 4),
                   'mean_brier': round(float(np.mean([x[1] for x in v])), 4),
                   'n_folds': len(v)} for k, v in sorted(means.items())},
              open(O / 'calibration_means.json', 'w'), indent=1)
    print(f'wrote 5 files to {O}: {len(cal)} calibration rows, {len(bins)} bins, {len(conf_rows)} confusion cells, {len(part)} participant rows')


if __name__ == '__main__':
    main()
