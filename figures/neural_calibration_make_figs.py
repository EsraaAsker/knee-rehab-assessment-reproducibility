# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: figures/neural_calibration_make_figs.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import fig_data as D

plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'figure.dpi': 300})
ARMS = ['base', 'loo', 'w16']
ACOL = {'base': '#1f4e79', 'loo': '#2e7d32', 'w16': '#a33b1f'}
LV = ['L1', 'L2', 'L3']
LVN = {'L1': 'L1 exercise (3-way)', 'L2': 'L2 correct vs wrong', 'L3': 'L3 error type, truly-wrong only'}

fig, axs = plt.subplots(3, 6, figsize=(13.5, 7.2))
for r, lv in enumerate(LV):
    for c, (arm, f) in enumerate([(a, f) for f in (0, 1) for a in ARMS]):
        ax = axs[r, c]
        if (arm, f) not in D.CM or lv not in D.CM[(arm, f)]:
            ax.axis('off'); ax.text(.5, .5, 'not run', ha='center', va='center', color='grey'); continue
        m = np.array(D.CM[(arm, f)][lv]); n = m.sum()
        norm = m / np.maximum(m.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, str(m[i, j]), ha='center', va='center',
                        color='white' if norm[i, j] > .55 else 'black', fontsize=9)
        ax.set_xticks(range(m.shape[1])); ax.set_yticks(range(m.shape[0]))
        lab = ['correct', 'wrong'] if m.shape[0] == 2 else ['squat', 'extension', 'gait']
        if lv == 'L3': lab = ['error 1', 'error 2']
        ax.set_xticklabels(lab, fontsize=7); ax.set_yticklabels(lab, fontsize=7)
        ax.set_title(f'{arm}, fold {f}\n{LVN[lv]}\nn = {n} trials', fontsize=8)
        if c == 0: ax.set_ylabel('true', fontsize=8)
        if r == 2: ax.set_xlabel('predicted', fontsize=8)
fig.suptitle('Trial-level confusion matrices, KneE-PAD participant-disjoint folds 0 and 1\ncounts shown, colour row-normalised; test trials of that fold only', fontsize=9)
fig.tight_layout(rect=[0, 0, 1, .94])
fig.savefig('fig1_confusion_folds01.png', dpi=300)
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for k, f in enumerate((0, 1)):
    ax = axs[k]
    subs = sorted({s for a in ARMS if (a, f) in D.PART for s in D.PART[(a, f)]})
    x = np.arange(len(subs)); w = .26
    for i, a in enumerate(ARMS):
        if (a, f) not in D.PART: continue
        v = [D.PART[(a, f)].get(s, (np.nan, 0))[0] for s in subs]
        nn = [D.PART[(a, f)].get(s, (np.nan, 0))[1] for s in subs]
        ax.bar(x + (i - 1) * w, v, w, label=a, color=ACOL[a], alpha=.9)
        for xi, vi, ni in zip(x + (i - 1) * w, v, nn):
            if not np.isnan(vi): ax.text(xi, vi + .015, str(ni), ha='center', fontsize=6, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([f'S{s}' for s in subs])
    ax.set_ylim(0, 1.05); ax.set_ylabel('9-class trial accuracy')
    ax.set_title(f'fold {f}: held-out participants (n = {len(subs)} subjects)\nnumbers above bars are that participant test trials', fontsize=8)
    ax.legend(fontsize=8); ax.grid(axis='y', alpha=.3)
fig.suptitle('Per-participant test accuracy rather than fold means, folds 0 and 1\neach participant is a test subject once; fold means hide participants near chance', fontsize=9)
fig.tight_layout(rect=[0, 0, 1, .9])
fig.savefig('fig2_participant_accuracy.png', dpi=300)
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for k, f in enumerate((0, 1)):
    ax = axs[k]
    for a in ARMS:
        if (a, f) not in D.CAL: continue
        e, b, bins = D.CAL[(a, f)]
        conf = [x[1] for x in bins]; acc = [x[2] for x in bins]; n = [x[0] for x in bins]
        ax.plot([0, 1], [0, 1], 'k--', lw=.8)
        ax.plot(conf, acc, 'o-', color=ACOL[a], label=f'{a}: ECE {e:.3f}, Brier {b:.3f}')
        for ci, ai, ni in zip(conf, acc, n):
            ax.annotate(str(ni), (ci, ai), textcoords='offset points', xytext=(0, -10), fontsize=6, color=ACOL[a], ha='center')
    ax.set_xlim(.45, 1.0); ax.set_ylim(.4, 1.0)
    ax.set_xlabel('mean confidence in bin (L2 head, max prob)')
    ax.set_ylabel('empirical accuracy')
    ax.set_title(f'fold {f}, L2, test trials of that fold\nnumbers are trials in the bin', fontsize=8)
    ax.legend(fontsize=7, loc='upper left'); ax.grid(alpha=.3)
fig.suptitle('Reliability of the L2 head, 10 equal-width bins over [0,1]\nbins below 0.5 are empty in every fold: this model never predicts below 0.5 confidence', fontsize=9)
fig.tight_layout(rect=[0, 0, 1, .88])
fig.savefig('fig3_reliability_L2.png', dpi=300)
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 2.8))
for k, (name, idx) in enumerate((('ECE (10 equal-width bins)', 0), ('Brier score', 1))):
    ax = axs[k]
    M = np.full((3, 5), np.nan)
    for i, a in enumerate(ARMS):
        for f in range(5):
            if (a, f) in D.CAL: M[i, f] = D.CAL[(a, f)][idx]
    im = ax.imshow(M, cmap='viridis', aspect='auto')
    for i in range(3):
        for f in range(5):
            if np.isnan(M[i, f]): ax.text(f, i, 'not run', ha='center', va='center', fontsize=7, color='grey')
            else: ax.text(f, i, f'{M[i, f]:.3f}', ha='center', va='center', fontsize=8,
                          color='white' if M[i, f] < np.nanmean(M) else 'black')
    ax.set_xticks(range(5)); ax.set_xticklabels([f'fold {i}' for i in range(5)])
    ax.set_yticks(range(3)); ax.set_yticklabels(ARMS)
    ax.set_title(f'L2 {name}', fontsize=8)
    fig.colorbar(im, ax=ax, fraction=.046)
fig.suptitle('L2 calibration by arm and fold; w16 has only folds 0 and 1 so far, shown as not run rather than filled in', fontsize=9)
fig.tight_layout(rect=[0, 0, 1, .85])
fig.savefig('fig4_calibration_heatmap.png', dpi=300)
plt.close(fig)
print('wrote 4 figures')
