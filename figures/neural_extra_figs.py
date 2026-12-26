# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: figures/neural_extra_figs.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9})
ACOL = {'base': '#1f4e79', 'loo': '#2e7d32', 'w16': '#a33b1f'}
CURVES = {
 ('base',0):[0.424,0.487,0.457,0.508,0.516,0.513,0.543,0.611,0.610,0.608,0.602,0.600,0.621,0.641,0.652,0.578,0.655,0.631,0.639,0.637,0.656,0.640,0.623,0.635,0.637],
 ('base',1):[0.455,0.464,0.519,0.554,0.595,0.579,0.596,0.564,0.615,0.581,0.583,0.559,0.577,0.586,0.591,0.581,0.598,0.581,0.575,0.569,0.582,0.585,0.584,0.587,0.581],
 ('base',2):[0.485,0.572,0.619,0.520,0.553,0.515,0.535,0.608,0.547,0.543,0.579,0.561,0.573,0.593,0.559,0.571,0.556,0.578,0.569,0.556,0.559,0.574,0.570,0.563,0.577],
 ('base',3):[0.493,0.529,0.556,0.551,0.548,0.583,0.587,0.550,0.544,0.574,0.557,0.547,0.549,0.556,0.555,0.558,0.544,0.559,0.551,0.541,0.538,0.554,0.547,0.548,0.548],
 ('base',4):[0.479,0.549,0.535,0.540,0.535,0.656,0.634,0.623,0.631,0.632,0.660,0.653,0.627,0.648,0.644,0.664,0.635,0.663,0.644,0.649,0.657,0.669,0.667,0.661,0.665],
 ('loo',0):[0.553,0.585,0.512,0.665,0.641,0.613,0.673,0.672,0.656,0.639,0.659,0.652,0.634,0.695,0.673,0.673,0.673,0.707,0.695,0.702,0.703,0.707,0.716,0.697,0.701],
 ('loo',1):[0.565,0.534,0.617,0.536,0.616,0.673,0.692,0.665,0.661,0.682,0.666,0.664,0.667,0.680,0.675,0.663,0.675,0.686,0.668,0.694,0.682,0.675,0.671,0.673,0.683],
 ('loo',2):[0.506,0.613,0.582,0.611,0.585,0.592,0.621,0.585,0.594,0.552,0.621,0.607,0.607,0.607,0.617,0.605,0.610,0.612,0.607,0.614,0.610,0.610,0.610,0.610,0.615],
 ('loo',3):[0.472,0.545,0.516,0.574,0.580,0.596,0.614,0.624,0.671,0.607,0.567,0.598,0.564,0.629,0.639,0.587,0.597,0.612,0.590,0.613,0.616,0.622,0.623,0.623,0.621],
 ('loo',4):[0.494,0.587,0.466,0.469,0.522,0.597,0.561,0.621,0.580,0.533,0.585,0.558,0.604,0.589,0.570,0.567,0.587,0.545,0.587,0.560,0.561,0.558,0.543,0.566,0.576],
 ('w16',0):[0.449,0.488,0.500,0.577,0.528,0.466,0.496,0.594,0.611,0.585,0.597,0.591,0.584,0.596,0.608,0.605,0.593,0.613,0.602,0.604,0.614,0.605,0.606,0.616,0.609],
 ('w16',1):[0.442,0.512,0.495,0.503,0.572,0.529,0.578,0.609,0.607,0.599,0.560,0.562,0.588,0.599,0.630,0.600,0.588,0.611,0.572,0.570,0.604,0.579,0.586,0.596,0.602],
}
SEL = {('base',0):21,('base',1):9,('base',2):3,('base',3):7,('base',4):22,
       ('loo',0):23,('loo',1):20,('loo',2):7,('loo',3):9,('loo',4):8,
       ('w16',0):24,('w16',1):15}
NTEST = {0:420,1:425,2:432,3:380,4:427}
PROBE = {'base':[0.8599,0.8608,0.8963,0.8887,0.8551], 'loo':[0.7471,0.7572,0.7745,0.7769,0.7702], 'w16':[0.1843,0.1497]}
M = {'L2':{'base':[0.7319,0.6771,0.6717,0.7110,0.7740],'loo':[0.7643,0.7901,0.7881,0.7031,0.7481],'w16':[0.7263,0.7631]},
     'L3':{'base':[0.6871,0.6573,0.6497,0.8178,0.8258],'loo':[0.7600,0.8469,0.8545,0.8374,0.7503],'w16':[0.7519,0.7780]}}

# fig5 learning curves
fig, axs = plt.subplots(1, 5, figsize=(15, 3.2), sharey=True)
for F, ax in enumerate(axs):
    for a in ('base', 'loo', 'w16'):
        if (a, F) not in CURVES: continue
        y = CURVES[(a, F)]; ep = SEL[(a, F)]
        ax.plot(range(1, 26), y, color=ACOL[a], lw=1.2, label=a)
        ax.plot([ep], [y[ep - 1]], 'o', color=ACOL[a], ms=6, mfc='white', mew=1.4)
    ax.set_title(f'fold {F}, n test = {NTEST[F]}\ncircle = selected checkpoint', fontsize=8)
    ax.set_xlabel('epoch'); ax.grid(alpha=.3)
    if F == 0: ax.set_ylabel('inner-validation flat 9-class macro-F1'); ax.legend(fontsize=7)
fig.suptitle('Inner-validation curves, 25 epochs, one panel per fold; the selected checkpoint is the epoch the test numbers come from', fontsize=9)
fig.tight_layout(rect=[0, 0, 1, .9])
fig.savefig('neural_fig5_learning_curves.png', dpi=300); plt.close(fig)

# fig6 probe
fig, ax = plt.subplots(figsize=(7, 3.6))
x = np.arange(5); w = .26
for i, a in enumerate(('base', 'loo', 'w16')):
    v = PROBE[a] + [np.nan] * (5 - len(PROBE[a]))
    ax.bar(x + (i - 1) * w, v, w, color=ACOL[a], label=a)
    for xi, vi in zip(x + (i - 1) * w, v):
        if not np.isnan(vi): ax.text(xi, vi + .015, f'{vi:.3f}', ha='center', fontsize=6, rotation=90)
ax.axhline(1 / 31, ls='--', c='k', lw=.8)
ax.text(4.4, 1 / 31 + .01, 'chance 1/31', fontsize=7, ha='right')
ax.set_xticks(x); ax.set_xticklabels([f'fold {i}' for i in range(5)])
ax.set_ylim(0, 1); ax.set_ylabel('subject-identity probe accuracy (5-fold CV)')
ax.set_title('Identity probe per fold and arm\n128-component input for base and loo; w16 is a 16-component probe and not comparable', fontsize=8)
ax.legend(fontsize=8, ncol=3, loc='upper center', bbox_to_anchor=(.5, -.12), frameon=False)
ax.grid(axis='y', alpha=.3)
fig.tight_layout(); fig.savefig('neural_fig6_probe.png', dpi=300); plt.close(fig)

# fig7 metric heatmaps
fig, axs = plt.subplots(1, 2, figsize=(10, 2.9))
for k, lv in enumerate(('L2', 'L3')):
    ax = axs[k]
    A = np.full((3, 5), np.nan)
    for i, a in enumerate(('base', 'loo', 'w16')):
        for f, v in enumerate(M[lv][a]): A[i, f] = v
    im = ax.imshow(A, cmap='RdYlGn', vmin=.6, vmax=.9, aspect='auto')
    for i in range(3):
        for f in range(5):
            if np.isnan(A[i, f]): ax.text(f, i, 'not run', ha='center', va='center', fontsize=7, color='grey')
            else: ax.text(f, i, f'{A[i,f]:.3f}', ha='center', va='center', fontsize=8)
    ax.set_xticks(range(5)); ax.set_xticklabels([f'fold {i}' for i in range(5)])
    ax.set_yticks(range(3)); ax.set_yticklabels(('base', 'loo', 'w16'))
    ax.set_title(f'{lv} balanced accuracy, test trials of each fold', fontsize=8)
    fig.colorbar(im, ax=ax, fraction=.046)
fig.suptitle('Per-fold classification results by arm; w16 folds 2 to 4 not yet run and shown as not run', fontsize=9)
fig.tight_layout(rect=[0, 0, 1, .85]); fig.savefig('neural_fig7_perfold_metrics.png', dpi=300); plt.close(fig)
print('wrote fig5, fig6, fig7')
