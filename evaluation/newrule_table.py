# WHAT IT DOES: New-rule vs old-rule comparison, per fold and seed-averaged, for both arms. Reads: new rule /downloads/exp/port4work/eval4_f<F>_<arm>[_s<seed>].json old rule /downloads/exp/port/eval_f<F>_<arm>_s<seed>.json (seeds 2 and 
# FILE: evaluation/newrule_table.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""New-rule vs old-rule comparison, per fold and seed-averaged, for both arms.

Reads:
  new rule  /downloads/exp/port4work/eval4_f<F>_<arm>[_s<seed>].json
  old rule  /downloads/exp/port/eval_f<F>_<arm>_s<seed>.json  (seeds 2 and 3, this box)
  old rule seed 1 comes from the manuscript's Table 2 (their machine), hard-coded below and labelled.

Prints, per arm: per-fold table for each seed and each rule, then the seed-averaged row
(mean across seeds of the per-fold mean, SD across seeds), plus fold SD within each seed.
"""
import json, pathlib
import numpy as np

NEW = pathlib.Path('/downloads/exp/port4work')
OLD = pathlib.Path('/downloads/exp/port')
ARMS = ['base', 'loo']
METRICS = ['L2', 'L3', 'SqL3', 'ExtL3']

# Manuscript Table 2, seed 1, old rule, their machine.
PAPER = {
    'base': {'L2': [72.15, 67.71, 67.17, 71.10, 77.40],
             'L3': [68.27, 65.73, 64.97, 81.78, 82.58],
             'SqL3': [52.89, 50.00, 55.71, 67.96, 80.87],
             'ExtL3': [81.94, 81.76, 74.93, 98.84, 85.36]},
    'loo': {'L2': [76.43, 79.01, 78.81, 70.31, 74.81],
            'L3': [76.00, 84.69, 85.45, 83.74, 75.03],
            'SqL3': [53.57, 82.90, 84.97, 70.54, 57.43],
            'ExtL3': [95.37, 86.62, 89.03, 97.54, 89.40]},
}
# Manuscript arm means for seed 1, old rule (per-fold L3 values are not in hand, arm mean is).
PAPER_ARM = {
    'base': {'L3': 72.67, 'SqL3': 61.49, 'ExtL3': 84.56},
    'loo': {'L3': 80.98, 'SqL3': 69.88, 'ExtL3': 91.59},
}


def load(d, arm, seed, rule):
    suf = '' if seed == 1 else f'_s{seed}'
    tag = 'eval4' if rule == 'new' else 'eval'
    out = {k: [] for k in METRICS}
    for F in range(5):
        p = d / f'{tag}_f{F}_{arm}{suf}.json'
        if not p.exists():
            return None
        j = json.load(open(p))
        for k in METRICS:
            out[k].append(round(float(j[k]) * 100, 2))
    return out


def show(arm):
    print(f'\n================ {arm.upper()} ================')
    rows = {}
    for rule, d in (('old', OLD), ('new', NEW)):
        for seed in (1, 2, 3):
            r = load(d, arm, seed, rule)
            if r is None and rule == 'old' and seed == 1 and arm in PAPER:
                r = {k: PAPER[arm][k] for k in METRICS}
            if r is None:
                print(f'  {rule} seed {seed}: incomplete, skipped')
                continue
            rows[(rule, seed)] = r
            print(f'  {rule} s{seed}: ' + '  '.join(
                f'{k} ' + ('[' + ', '.join("--" if x is None else f"{x:.2f}" for x in r[k]) + ']')
                for k in METRICS))
    print()
    for k in METRICS:
        print(f'  -- {k} --')
        for rule in ('old', 'new'):
            seedmeans = []
            for seed in (1, 2, 3):
                r = rows.get((rule, seed))
                if not r or None in r[k]:
                    continue
                v = np.array(r[k])
                seedmeans.append(v.mean())
                print(f'    {rule} s{seed}: fold mean {v.mean():.2f}  fold SD {v.std(ddof=1):.2f}  '
                      f'per fold {[round(float(x), 2) for x in v]}')
            if seedmeans:
                sm = np.array(seedmeans)
                sd = sm.std(ddof=1) if len(sm) > 1 else float('nan')
                print(f'    {rule} SEED-AVERAGED ({len(sm)} seeds): {sm.mean():.2f}  SD across seeds {sd:.2f}')
        o = rows.get(('old', 1)) and np.array(rows[('old', 1)][k])
        nseeds = [np.array(rows[('new', s)][k]).mean() for s in (1, 2, 3) if ('new', s) in rows]
        oseeds = []
        for s in (1, 2, 3):
            r = rows.get(('old', s))
            if not r:
                continue
            if None in r[k]:
                if s == 1 and k in PAPER_ARM[arm]:
                    oseeds.append(PAPER_ARM[arm][k])
                continue
            oseeds.append(np.array(r[k]).mean())
        if nseeds and oseeds:
            print(f'    CHANGE (seed-averaged): {np.mean(nseeds):+.2f} new vs {np.mean(oseeds):+.2f} old '
                  f'= {np.mean(nseeds) - np.mean(oseeds):+.2f}')


for arm in ARMS:
    show(arm)
