# WHAT IT DOES: Reduce the port's per-window predictions to the calibration and figure tables. Run on the machine that holds /home/ubuntu/port/infer_f<fold>_<arm>.npz, with the project venv: /home/ubuntu/portpkg/.venv-port/bin/python ex
# FILE: evaluation/extract_from_infer_npz.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""Reduce the port's per-window predictions to the calibration and figure tables.

Run on the machine that holds /home/ubuntu/port/infer_f<fold>_<arm>.npz, with the project venv:
    /home/ubuntu/portpkg/.venv-port/bin/python extract_from_infer_npz.py

Reads only. Prints one line per arm/fold/level plus reliability bins, per-participant accuracy,
confusion counts and the 25-epoch inner-validation curves. Those printed values are what
cal_export.py holds in transcription; this script is the thing that produced them.
"""
import numpy as np, json, pathlib
W = pathlib.Path('/home/ubuntu/port'); P = W / 'pack'
S = pathlib.Path('/home/ubuntu/run_full_work/run_full/cv/splits')

def ece(c, a, b=10):
    e = np.linspace(0, 1, b + 1); tot = 0.0; rows = []
    for i in range(b):
        m = ((c > e[i]) & (c <= e[i + 1])) if i else ((c >= 0) & (c <= e[1])); n = int(m.sum())
        rows.append((n, round(float(c[m].mean()), 3) if n else 0, round(float(a[m].mean()), 3) if n else 0))
        if n: tot += n / len(c) * abs(a[m].mean() - c[m].mean())
    return tot, rows

def sel(c, a):
    o = np.argsort(-c)
    return [round(float(a[o[:max(1, int(round(k * len(c))))]].mean()), 4) for k in (.5, .7, .8, .9, 1.)]

def brier(p, t):
    Y = np.zeros_like(p); Y[np.arange(len(t)), t] = 1
    return float(((p - Y) ** 2).sum(1).mean())

for cfg in ('base', 'loo', 'w16'):
    wh = 'loo' if cfg == 'loo' else 'base'
    L = np.load(P / f'labels_{wh}.npy'); T = [str(x) for x in np.load(P / f'tids_{wh}.npy', allow_pickle=True)]
    ix = {t: i for i, t in enumerate(T)}
    for F in range(5):
        f = W / f'infer_f{F}_{cfg}.npz'
        if not f.exists(): continue
        pr = np.load(f)['probs']; sp = json.load(open(S / f'subject_independent_fold{F}.json'))
        te = np.array([ix[t] for t in sp['test'] if t in ix])
        tp = pr.reshape(len(L), 4, 16).mean(1)          # trial-level: mean of the four window distributions
        ec = L % 3
        for lvl, sl, tt, sm in (('L1', slice(0, 3), L // 3, np.ones(len(L), bool)),
                                ('L2', slice(3, 5), (ec != 0).astype(int), np.ones(len(L), bool)),
                                ('L3', slice(5, 7), ec - 1, ec != 0)):
            m = sm[te]; p = tp[te][:, sl][m]; t = tt[te][m]
            c = p.max(1); a = (p.argmax(1) == t).astype(float)
            E, rows = ece(c, a)
            print(f'{cfg} f{F} {lvl} n={len(t)} ece={E:.4f} brier={brier(p, t):.4f} sel={sel(c, a)}')
            if lvl == 'L2': print(' bins', rows)
        sub = np.array([int(s.split('/')[0].split('_')[1]) for s in np.array(T)[te]])
        a9 = (tp[te][:, 7:16].argmax(1) == L[te])
        print(' part ' + ' '.join(f'{s}:{a9[sub == s].mean():.2f}/{int((sub == s).sum())}' for s in np.unique(sub)))
        cm = np.zeros((3, 3), int); np.add.at(cm, ((L // 3)[te], tp[te][:, 0:3].argmax(1)), 1); print(' cmL1', cm.tolist())
        cm2 = np.zeros((2, 2), int); np.add.at(cm2, ((ec[te] != 0).astype(int), tp[te][:, 3:5].argmax(1)), 1); print(' cmL2', cm2.tolist())
        w = ec[te] != 0; cm3 = np.zeros((2, 2), int); np.add.at(cm3, ((ec[te] - 1)[w], (tp[te][:, 5:7].argmax(1))[w]), 1); print(' cmL3', cm3.tolist())

for cfg in ('base', 'loo', 'w16'):
    for F in range(5):
        g = W / f'log2_f{F}_{cfg}.json'
        if g.exists(): print('curve', cfg, F, ' '.join(f"{e['inner_flat_macro_f1']:.3f}" for e in json.load(open(g))))
