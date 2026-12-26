# WHAT IT DOES: Item 1: confident-window aggregation instead of the four-window mean. Scored from saved per-window probabilities, no training. Three rules per trial: mean - the paper's rule: mean of the four window distributions, then a
# FILE: evaluation/agg_windows4.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""Item 1: confident-window aggregation instead of the four-window mean.

Scored from saved per-window probabilities, no training. Three rules per trial:
  mean   - the paper's rule: mean of the four window distributions, then argmax
  conf   - the single window whose Wrong probability is furthest from 0.5, then argmax
  top2   - the mean of the two windows furthest from 0.5
Scored on L2 (Correct vs Wrong), L3 (error type on truly-wrong trials), and L3 inside squat
and extension separately, so a squat gain paid for by extension is visible.
"""
import csv, glob, sys
from collections import defaultdict
import numpy as np
from sklearn.metrics import balanced_accuracy_score

SEEDS = [1, 2, 3]
ARMS = ['base', 'loo']
METRICS = ['L2', 'L3', 'SqL3', 'ExtL3']


def load(arm, seed, fold):
    rows = [r for r in csv.DictReader(open(f'/downloads/exp/preds4/preds4_window_{arm}_s{seed}_f{fold}.csv'))
            if r['split'] == 'test']
    d = defaultdict(list)
    for r in rows:
        d[r['trial']].append(r)
    trials = []
    for t, ws in d.items():
        ws = sorted(ws, key=lambda r: int(r['window']))
        trials.append(dict(
            trial=t, exercise=int(ws[0]['exercise']), eclass=int(ws[0]['eclass']),
            pw=np.array([float(r['p_wrong']) for r in ws]),
            e1=np.array([float(r['pE1']) for r in ws]),
            e2=np.array([float(r['pE2']) for r in ws])))
    return trials


def agg(p, rule):
    if rule == 'mean':
        return float(p.mean())
    conf = np.argsort(-np.abs(p - 0.5))
    if rule == 'conf':
        return float(p[conf[0]])
    return float(p[conf[:2]].mean())


def score(trials, rule):
    out = {}
    lab = np.array([1 if t['eclass'] > 0 else 0 for t in trials])
    pred = np.array([1 if agg(t['pw'], rule) >= 0.5 else 0 for t in trials])
    out['L2'] = balanced_accuracy_score(lab, pred) * 100
    for name, sel in (('L3', lab == 1),
                      ('SqL3', (lab == 1) & np.array([t['exercise'] == 0 for t in trials])),
                      ('ExtL3', (lab == 1) & np.array([t['exercise'] == 1 for t in trials]))):
        idx = np.flatnonzero(sel)
        if len(idx) < 2:
            out[name] = None
            continue
        y = np.array([trials[i]['eclass'] - 1 for i in idx])
        if len(set(y)) < 2:
            out[name] = None
            continue
        pr = np.array([0 if agg(trials[i]['e1'], rule) >= agg(trials[i]['e2'], rule) else 1 for i in idx])
        out[name] = balanced_accuracy_score(y, pr) * 100
    return out


results = {}
for arm in ARMS:
    for seed in SEEDS:
        for fold in range(5):
            trials = load(arm, seed, fold)
            for rule in ('mean', 'conf', 'top2'):
                results[(arm, seed, fold, rule)] = score(trials, rule)

print(f"{'arm':4} {'metric':6} {'rule':5} {'mean':>7} {'sd':>6}   per-fold")
summary = {}
for arm in ARMS:
    for met in METRICS:
        for rule in ('mean', 'conf', 'top2'):
            vals = [results[(arm, s, f, rule)][met] for s in SEEDS for f in range(5)]
            vals = [v for v in vals if v is not None]
            summary[(arm, met, rule)] = (float(np.mean(vals)), float(np.std(vals, ddof=1)), vals)
            print(f'{arm:4} {met:6} {rule:5} {np.mean(vals):7.2f} {np.std(vals, ddof=1):6.2f}   '
                  + ' '.join(f'{v:.1f}' for v in vals))

print()
print('Change from the mean rule, points (positive = aggregation helps):')
for arm in ARMS:
    for met in METRICS:
        m = summary[(arm, met, 'mean')][0]
        c = summary[(arm, met, 'conf')][0]
        t = summary[(arm, met, 'top2')][0]
        print(f'{arm:4} {met:6} conf {c - m:+6.2f}   top2 {t - m:+6.2f}')
