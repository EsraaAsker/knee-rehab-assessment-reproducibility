# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: experiments/experiment_11/make_figures.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python make_figures.py
#
#!/usr/bin/env python3
import glob, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = '/downloads/gaitex_neural/results'
neural = sorted(json.load(open(OUT + '/folds_augmented.json')), key=lambda r: r['fold'])
desc = sorted(json.load(open(OUT + '/descriptor_folds.json')), key=lambda r: r['fold'])
cap = ('GAITEX, derived pseudo-inertial channels (gravity projection + turn rate from orientation), '
       'leave-one-subject-out, 19 folds, one held-out subject per fold, 160-344 test windows per fold.')

subs = [r['held'] for r in neural]
x = np.arange(len(subs)); w = 0.4
fig, ax = plt.subplots(figsize=(11, 4.2), dpi=300)
ax.bar(x - w/2, [100*r['L2'] for r in neural], w, label='her network', color='#3b6ea5')
ax.bar(x + w/2, [100*r['L2_bin'] for r in desc], w, label='ExtraTrees (descriptors)', color='#c46a3f')
ax.axhline(50, color='k', lw=.8, ls='--')
ax.text(len(subs)-0.4, 51.5, 'chance', fontsize=7, ha='right')
ax.set_xticks(x); ax.set_xticklabels(subs, rotation=45, ha='right', fontsize=7)
ax.set_ylabel('L2 balanced accuracy (%)'); ax.set_ylim(30, 100)
ax.set_title('L2 correct vs error per held-out subject', fontsize=9)
ax.legend(fontsize=7, frameon=False, loc='lower left')
ax.text(0.0, -0.42, cap, transform=ax.transAxes, fontsize=6, va='top')
fig.tight_layout(); fig.savefig('/downloads/gaitex_neural/fig1_L2_per_fold.png', bbox_inches='tight')

def ms(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    return 100*np.mean(v), 100*np.std(v, ddof=1), len(v)
pairs = [('rd L2', 'L2_flat_rd', 'L2_rd'), ('rgs L2', 'L2_flat_rgs', 'L2_rgs'),
         ('rd L3', 'L3_rd', 'L3_rd'), ('rgs L3', 'L3_rgs', 'L3_rgs')]
fig, ax = plt.subplots(figsize=(7, 3.6), dpi=300)
xs = np.arange(len(pairs))
for off, rows, lab, col in ((-0.18, neural, 'her network', '#3b6ea5'), (0.18, desc, 'ExtraTrees', '#c46a3f')):
    m = [ms(rows, a if rows is neural else b)[0] for _, a, b in pairs]
    s = [ms(rows, a if rows is neural else b)[1] for _, a, b in pairs]
    ax.bar(xs + off, m, 0.34, yerr=s, capsize=2, label=lab, color=col, error_kw=dict(lw=.8))
ax.axhline(50, color='k', lw=.8, ls='--')
ax.set_xticks(xs); ax.set_xticklabels([p[0] for p in pairs], fontsize=8)
ax.set_ylabel('balanced accuracy (%)'); ax.set_ylim(0, 105)
ax.set_title('per exercise, mean +/- SD over folds', fontsize=9)
ax.legend(fontsize=7, frameon=False, loc='lower right')
ax.text(0.0, -0.30, cap + ' L3 is 3-way on truly-wrong windows, 120-260 per fold.', transform=ax.transAxes, fontsize=6, va='top')
fig.tight_layout(); fig.savefig('/downloads/gaitex_neural/fig2_per_exercise.png', bbox_inches='tight')
print('figs written')
