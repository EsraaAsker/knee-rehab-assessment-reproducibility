# WHAT IT DOES: Experiment 1 (offline arm): window aggregation as a decision-layer arm. Everything is computed from the archived per-window prediction files; no model is retrained. Rules are applied at the trial level: the trial decisio
# FILE: experiments/experiment_14/exp1_offline.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python exp1_offline.py
#
"""Experiment 1 (offline arm): window aggregation as a decision-layer arm.

Everything is computed from the archived per-window prediction files; no model is retrained.
Rules are applied at the trial level: the trial decision is a function of the four window
distributions. 'mean' is the archived rule. 'maxconf' takes the window whose own head is most
confident and uses that window's decision. The rule used for the headline 'maxconf' row was
chosen after looking at held-out folds (it came out of the XAI analysis), so its test-set gain
is optimistic; the unbiased version picks the rule on inner validation only and is reported
beside it.
"""
import json, pathlib
import numpy as np
from sklearn.metrics import balanced_accuracy_score as bacc

D = pathlib.Path('/downloads')
WORK = pathlib.Path('/downloads/exp/port')
PACK = WORK / 'pack'
OUT = pathlib.Path('/downloads/exp/results'); OUT.mkdir(parents=True, exist_ok=True)

labels = np.load(PACK / 'labels_base.npy')
tids = np.array([str(t) for t in np.load(PACK / 'tids_base.npy', allow_pickle=True)])
idx = {t: i for i, t in enumerate(tids)}
ex, ec = labels // 3, labels % 3
wrong = ec != 0
SPL = {F: json.load(open(D / f'splits/subject_independent_fold{F}.json')) for F in range(5)}
TE = {F: np.array([idx[t] for t in SPL[F]['test']]) for F in range(5)}
VA = {F: np.array([idx[t] for t in SPL[F]['inner_val']]) for F in range(5)}


def load(cfg, F):
    z = np.load(D / f'infer_f{F}_{cfg}.npz')
    return z['probs'].reshape(len(labels), 4, 16)


def decisions(pw, head):
    """Return dict rule -> trial decision, for one head slice pw (n,4,k)."""
    out = {}
    wp = pw.argmax(2)
    conf = pw.max(2)
    n = len(pw)
    ar = np.arange(n)
    out['mean'] = pw.mean(1).argmax(1)
    out['median'] = np.median(pw, 1).argmax(1)
    out['maxconf'] = wp[ar, conf.argmax(1)]
    out['minconf'] = wp[ar, conf.argmin(1)]
    mv = np.zeros(n, int)
    for i in range(n):
        c = np.bincount(wp[i], minlength=pw.shape[2])
        mv[i] = c.argmax() if (c == c.max()).sum() == 1 else pw[i].mean(0).argmax()
    out['vote'] = mv
    return out


def score(y, pred, mask):
    if mask.sum() == 0 or len(np.unique(y[mask])) < 2:
        return float('nan')
    return float(bacc(y[mask], pred[mask]))


rows = []
# --- alignment check: recompute archived fold-0 modea numbers from the npz with my labels ---
chk = {}
pr = load('modea', 0)
te = TE[0]
p3 = pr[:, :, 5:7]
d = decisions(p3, 'l3')['mean']
sel = te[wrong[te]]
chk['SqL3_mean_f0'] = score(ec[sel] - 1, d[sel], ex[sel] == 0)
chk['ExtL3_mean_f0'] = score(ec[sel] - 1, d[sel], ex[sel] == 1)
p2 = pr[:, :, 3:5]
d2 = decisions(p2, 'l2')['mean']
chk['L2_f0'] = score(wrong[te].astype(int), d2[te], np.ones(len(te), bool))
print('ALIGN', json.dumps({k: round(v, 4) for k, v in chk.items()}), flush=True)

for cfg, folds in (('modea', range(5)), ('w16', range(5)), ('base', [0]), ('w64', range(5))):
    if cfg == 'w64' and not (D / 'infer_f0_w64.npz').exists():
        continue
    for F in folds:
        pr = load(cfg, F)
        te, va = TE[F], VA[F]
        p1, p2, p3, p9 = pr[:, :, 0:3], pr[:, :, 3:5], pr[:, :, 5:7], pr[:, :, 7:16]
        for rule in ('mean', 'median', 'vote', 'maxconf', 'minconf'):
            d1 = decisions(p1, 'l1')[rule]
            d2 = decisions(p2, 'l2')[rule]
            d9 = decisions(p9, 'flat')[rule]
            d3 = decisions(p3, 'l3')[rule]
            m = np.ones(len(labels), bool); m[:] = False; m[te] = True
            sq = te[wrong[te] & (ex[te] == 0)]
            gt = te[wrong[te] & (ex[te] == 1)]
            row = dict(cfg=cfg, fold=F, rule=rule,
                       L1=float((d1[te] == ex[te]).mean()),
                       L2=score(wrong[te].astype(int), d2[te], np.ones(len(te), bool)),
                       L2_flat=score(wrong[te].astype(int), (d9[te] == 0).astype(int), np.ones(len(te), bool)),
                       L3=score(ec[te[wrong[te]]] - 1, d3[te[wrong[te]]], np.ones(int(wrong[te].sum()), bool)),
                       SqL3=score(ec[sq] - 1, d3[sq], np.ones(len(sq), bool)),
                       ExtL3=score(ec[gt] - 1, d3[gt], np.ones(len(gt), bool)))
            # inner-validation squat L3 for rule selection
            ivs = va[wrong[va] & (ex[va] == 0)]
            row['SqL3_inner'] = score(ec[ivs] - 1, d3[ivs], np.ones(len(ivs), bool))
            rows.append(row)

import csv
with open(OUT / 'exp1_aggregation_per_fold.csv', 'w', newline='') as f:
    wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wtr.writeheader(); wtr.writerows(rows)

# summary: mean +- sd per cfg and rule
summary = {}
for cfg in sorted({r['cfg'] for r in rows}):
    summary[cfg] = {}
    for rule in ('mean', 'median', 'vote', 'maxconf', 'minconf'):
        rs = [r for r in rows if r['cfg'] == cfg and r['rule'] == rule]
        summary[cfg][rule] = {k: [round(float(np.mean([r[k] for r in rs])), 4), round(float(np.std([r[k] for r in rs], ddof=1)), 4)]
                              for k in ('L1', 'L2', 'L2_flat', 'L3', 'SqL3', 'ExtL3')}
# per-fold deltas (maxconf - mean)
delta = {}
for cfg in sorted({r['cfg'] for r in rows}):
    folds = sorted({r['fold'] for r in rows if r['cfg'] == cfg})
    delta[cfg] = {}
    for k in ('L1', 'L2', 'L2_flat', 'L3', 'SqL3', 'ExtL3'):
        ds = []
        for F in folds:
            a = [r for r in rows if r['cfg'] == cfg and r['fold'] == F and r['rule'] == 'mean'][0][k]
            b = [r for r in rows if r['cfg'] == cfg and r['fold'] == F and r['rule'] == 'maxconf'][0][k]
            ds.append(round(b - a, 4))
        delta[cfg][k] = dict(per_fold=ds, mean=round(float(np.mean(ds)), 4), sd=round(float(np.std(ds, ddof=1)), 4) if len(ds) > 1 else None,
                             positive=int(sum(x > 0 for x in ds)), n=len(ds))
# inner-val rule selection per fold (squat)
picked = {}
for cfg in sorted({r['cfg'] for r in rows}):
    folds = sorted({r['fold'] for r in rows if r['cfg'] == cfg})
    picked[cfg] = []
    for F in folds:
        rs = [r for r in rows if r['cfg'] == cfg and r['fold'] == F and r['rule'] != 'minconf']
        best = max(rs, key=lambda r: r['SqL3_inner'])
        meanrow = [r for r in rs if r['rule'] == 'mean'][0]
        picked[cfg].append(dict(fold=F, picked=best['rule'], SqL3_inner=round(best['SqL3_inner'], 4),
                                test_picked=round(best['SqL3'], 4), test_mean=round(meanrow['SqL3'], 4)))
json.dump(dict(alignment_check=chk, summary=summary, delta_maxconf_minus_mean=delta, inner_val_pick=picked),
          open(OUT / 'exp1_summary.json', 'w'), indent=1)
print(json.dumps(dict(summary=summary, delta=delta, picked=picked), indent=1))
