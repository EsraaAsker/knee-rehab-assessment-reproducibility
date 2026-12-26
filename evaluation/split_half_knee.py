# WHAT IT DOES: Repetition-level split-half test of the base-to-gain relation for the 48-channel arm: unit is the test participant of each subject-independent fold, decision per trial is the mean of the four window distributions at p(wrong) >= 0.5, 400 random balanced half-splits, 2.5 and 97.5 percentiles, gain = accuracy(standardised) - accuracy(base) on the same half.
# READS: the exported per-trial predictions (preds4_trial_base_s1_f*.csv and preds4_trial_loo_s1_f*.csv)
# WRITES: SPLIT_HALF_48CH.json
# INVOKE: python split_half_knee.py (paths are set at the top of the file)
#
"""Repetition-level split-half test of the base-to-gain relation, KneE-PAD 48-channel arm.

Same design as the earlier split-half tests in this programme:
  unit = participant (test participants of each subject-independent fold)
  decision per trial = mean of the four window distributions, p(wrong) >= 0.5  (pred_wrong column)
  400 random balanced half-splits of each participant's repetitions
  2.5 / 97.5 percentiles over the 400 splits
  gain = accuracy(standardised, loo) - accuracy(base), same half

Reported:
  paper design  : one accuracy per participant over all their test repetitions
  split-half    : two accuracies per participant, one per half, correlated within half
  both with plain accuracy (fraction of correct decisions) and with balanced accuracy
  (mean of correct-recall and wrong-recall, undefined halves dropped and counted)

Reads the exported per-trial predictions from export_preds4.py.
"""
import csv
import json
import pathlib
import numpy as np

PRED = pathlib.Path('/downloads/knee_retrain/preds4')
FOLDS = range(5)
NSPLIT = 400
rng = np.random.default_rng(20261226)


def load(cfg, fold):
    rows = []
    with open(PRED / f'preds4_trial_{cfg}_s1_f{fold}.csv') as fh:
        for r in csv.DictReader(fh):
            if r['split'] != 'test':
                continue
            rows.append((r['participant'], int(r['eclass']) != 0, int(r['pred_wrong'])))
    return rows


def acc(rows):
    """plain accuracy and balanced accuracy over a list of (participant, is_wrong, pred_wrong)."""
    if not rows:
        return None, None
    y = np.array([r[1] for r in rows], bool)
    p = np.array([r[2] for r in rows], bool)
    plain = float((y == p).mean())
    rec_c = float((p[~y] == False).mean()) if (~y).any() else None      # noqa: E712
    rec_w = float((p[y] == True).mean()) if y.any() else None           # noqa: E712
    if rec_c is None or rec_w is None:
        bal = None
    else:
        bal = 0.5 * (rec_c + rec_w)
    return plain, bal


def by_participant(rows):
    d = {}
    for r in rows:
        d.setdefault(r[0], []).append(r)
    return d


def corr(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    def rank(a):
        a = np.asarray(a, float)
        o = a.argsort()
        r = np.empty(len(a), float)
        r[o] = np.arange(len(a))
        return r
    return corr(rank(x), rank(y))


def slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if x.std() == 0:
        return None
    return float(np.polyfit(x, y, 1)[0])


def main():
    data = {(cfg, f): load(cfg, f) for cfg in ('base', 'loo') for f in FOLDS}

    # ---- paper design: whole participant, one accuracy per participant-fold unit
    out = {'units': 0, 'designs': {}}
    for metric, idx in (('plain', 0), ('balanced', 1)):
        bx, gy, per_fold = [], [], []
        for f in FOLDS:
            b = by_participant(data[('base', f)])
            l = by_participant(data[('loo', f)])
            for p in sorted(b):
                ab = acc(b[p])[idx]
                al = acc(l[p])[idx]
                if ab is None or al is None:
                    continue
                bx.append(ab); gy.append(al - ab)
            # per-fold pooled gain, all test trials of the fold
            pb = acc(data[('base', f)])[idx]; pl = acc(data[('loo', f)])[idx]
            per_fold.append({'fold': f, 'base': round(pb, 4), 'loo': round(pl, 4),
                             'gain': round(pl - pb, 4), 'n_trials': len(data[('base', f)])})
        out['units'] = len(bx)
        out['designs'][metric] = {
            'paper_design': {
                'n_units': len(bx),
                'mean_base': round(float(np.mean(bx)), 4),
                'mean_gain': round(float(np.mean(gy)), 4),
                'pearson': round(corr(bx, gy), 4) if corr(bx, gy) is not None else None,
                'spearman': round(spearman(bx, gy), 4) if spearman(bx, gy) is not None else None,
                'slope': round(slope(bx, gy), 4) if slope(bx, gy) is not None else None,
            },
            'per_fold_pooled': per_fold,
        }

    # ---- split-half: 400 random balanced half-splits per participant
    for metric, idx in (('plain', 0), ('balanced', 1)):
        pe, sp, gains, dropped = [], [], [], 0
        for s in range(NSPLIT):
            rowsA, rowsB = [], []
            for f in FOLDS:
                b = by_participant(data[('base', f)])
                l = by_participant(data[('loo', f)])
                for p in sorted(b):
                    trials = list(range(len(b[p])))
                    rng.shuffle(trials)
                    h = len(trials) // 2
                    for target, sel in ((rowsA, trials[:h]), (rowsB, trials[h:])):
                        bb = [b[p][i] for i in sel]
                        ll = [l[p][i] for i in sel]
                        ab = acc(bb)[idx]; al = acc(ll)[idx]
                        if ab is None or al is None:
                            dropped += 1
                            continue
                        target.append((ab, al - ab))
            for target in (rowsA, rowsB):
                if len(target) < 3:
                    continue
                x = [t[0] for t in target]; y = [t[1] for t in target]
                c = corr(x, y); r = spearman(x, y)
                if c is not None:
                    pe.append(c)
                if r is not None:
                    sp.append(r)
                gains.append(float(np.mean(y)))
        out['designs'][metric]['split_half'] = {
            'n_splits': NSPLIT,
            'mean_gain': round(float(np.mean(gains)), 4),
            'gain_ci': [round(float(np.percentile(gains, 2.5)), 4),
                        round(float(np.percentile(gains, 97.5)), 4)],
            'pearson_mean': round(float(np.mean(pe)), 4) if pe else None,
            'pearson_ci': [round(float(np.percentile(pe, 2.5)), 4),
                           round(float(np.percentile(pe, 97.5)), 4)] if pe else None,
            'spearman_mean': round(float(np.mean(sp)), 4) if sp else None,
            'spearman_ci': [round(float(np.percentile(sp, 2.5)), 4),
                            round(float(np.percentile(sp, 97.5)), 4)] if sp else None,
            'unit_halves_dropped': dropped,
        }

    print(json.dumps(out, indent=1))
    pathlib.Path('/downloads/knee_retrain/notes/SPLIT_HALF_48CH.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
