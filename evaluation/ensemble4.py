# WHAT IT DOES: Ensemble row: average per-window predicted probabilities across seeds within each fold, then apply her trial rule (mean of the four window distributions, argmax) and score. Single-seed columns come from the same CSVs, so
# FILE: evaluation/ensemble4.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: /downloads/exp/ensemble4_table.csv; /downloads/exp/ensemble4_table.json
# INVOKE: imported or run without arguments; see the module body
#
"""Ensemble row: average per-window predicted probabilities across seeds within each fold,
then apply her trial rule (mean of the four window distributions, argmax) and score.
Single-seed columns come from the same CSVs, so the comparison is like-for-like."""
import csv, json
from collections import defaultdict
import numpy as np
from sklearn.metrics import balanced_accuracy_score

SEEDS = {'base': [1, 2, 3], 'loo': [1, 2, 3]}


def load(arm, seed, fold):
    p = f'/downloads/exp/preds4/preds4_window_{arm}_s{seed}_f{fold}.csv'
    rs = [r for r in csv.DictReader(open(p)) if r['split'] == 'test']
    d = defaultdict(list)
    for r in rs:
        d[r['trial']].append(r)
    return d


def trial_table(d, keys):
    out = []
    for trial, ws in d.items():
        ws = sorted(ws, key=lambda r: int(r['window']))
        rec = dict(trial=trial, participant=ws[0]['participant'],
                   exercise=int(ws[0]['exercise']), eclass=int(ws[0]['eclass']))
        for k in keys:
            rec[k] = float(np.mean([float(r[k]) for r in ws]))
        rec['vote_flat'] = float(np.mean([int(float(r['pred_wrong_flat'])) for r in ws]))
        out.append(rec)
    return out


def decide(tab, key):
    for r in tab:
        r[key] = r['p_wrong']
        r[key + '_E1'] = r['pE1']
        r[key + '_E2'] = r['pE2']
    return tab


def ba2(tab, predkey):
    lab = [1 if r['eclass'] > 0 else 0 for r in tab]
    pr = [1 if r[predkey] > 0.5 else 0 for r in tab]
    rec = []
    for c in (0, 1):
        idx = [i for i, l in enumerate(lab) if l == c]
        if not idx:
            return None
        rec.append(np.mean([pr[i] == c for i in idx]))
    return float(np.mean(rec)) * 100


def l3_ex(tab, key, ex=None):
    sub = [r for r in tab if r['eclass'] > 0 and (ex is None or r['exercise'] == ex)]
    if len(set(r['eclass'] for r in sub)) < 2:
        return None
    lab = [r['eclass'] - 1 for r in sub]
    pr = [0 if r[key + '_E1'] >= r[key + '_E2'] else 1 for r in sub]
    return float(balanced_accuracy_score(lab, pr)) * 100


res, rows = {}, []
for arm, seeds in SEEDS.items():
    per_fold_ens, per_fold_single = {}, {}
    for fold in range(5):
        tabs = []
        for s in seeds:
            tab = trial_table(load(arm, s, fold), ['p_wrong', 'pE1', 'pE2'])
            decide(tab, 'pw')
            per_fold_single.setdefault(s, []).append(
                dict(L2=ba2(tab, 'pw'), L3=l3_ex(tab, 'pw'), flat=ba2(tab, 'vote_flat'),
                     SqL3=l3_ex(tab, 'pw', 0), ExtL3=l3_ex(tab, 'pw', 1)))
            tabs.append(tab)
        merged = []
        for i in range(len(tabs[0])):
            rec = dict(tabs[0][i])
            for k in ('p_wrong', 'pE1', 'pE2', 'vote_flat'):
                rec[k] = float(np.mean([t[i][k] for t in tabs]))
            merged.append(rec)
        decide(merged, 'pw')
        per_fold_ens[fold] = dict(L2=ba2(merged, 'pw'), L3=l3_ex(merged, 'pw'),
                                  flat=ba2(merged, 'vote_flat'),
                                  SqL3=l3_ex(merged, 'pw', 0), ExtL3=l3_ex(merged, 'pw', 1))
    met = list(per_fold_ens[0].keys())
    summ, single_means = {}, {}
    for m in met:
        vals = [per_fold_ens[f][m] for f in range(5) if per_fold_ens[f][m] is not None]
        summ[m] = dict(mean=float(np.mean(vals)), sd_folds=float(np.std(vals, ddof=1)),
                       per_fold=[round(v, 2) for v in vals])
        sv = {s: [x[m] for x in per_fold_single[s] if x[m] is not None] for s in seeds}
        single_means[m] = dict(per_seed={str(s): round(float(np.mean(v)), 2) for s, v in sv.items()},
                               mean=float(np.mean([np.mean(v) for v in sv.values()])),
                               sd_seeds=float(np.std([np.mean(v) for v in sv.values()], ddof=1)))
    res[arm] = dict(seeds=seeds, ensemble=summ, single_seed=single_means)
    for m in met:
        e, s = summ[m], single_means[m]
        rows.append(dict(arm=arm, metric=m, seeds='+'.join(map(str, seeds)),
                         ensemble_mean=round(e['mean'], 2), ensemble_sd_folds=round(e['sd_folds'], 2),
                         single_mean=round(s['mean'], 2), single_sd_seeds=round(s['sd_seeds'], 2),
                         delta=round(e['mean'] - s['mean'], 2),
                         per_fold_ensemble=';'.join(f'{v:.2f}' for v in e['per_fold'])))

json.dump(res, open('/downloads/exp/ensemble4_table.json', 'w'), indent=1)
with open('/downloads/exp/ensemble4_table.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"{'arm':5} {'metric':7} {'ens':>7} {'SDf':>6} {'single':>7} {'SDs':>6} {'delta':>6}  per-fold ensemble")
for r in rows:
    print(f"{r['arm']:5} {r['metric']:7} {r['ensemble_mean']:7.2f} {r['ensemble_sd_folds']:6.2f} "
          f"{r['single_mean']:7.2f} {r['single_sd_seeds']:6.2f} {r['delta']:6.2f}  {r['per_fold_ensemble']}")
print()
print('per-seed five-fold means (single-seed rows):')
for arm in res:
    for m, v in res[arm]['single_seed'].items():
        print(f"  {arm} {m}: {v['per_seed']} mean {v['mean']:.2f} SDseeds {v['sd_seeds']:.2f}")
