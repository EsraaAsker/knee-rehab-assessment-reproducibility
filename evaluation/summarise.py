# WHAT IT DOES: Aggregate the GAITEX neural folds: per-fold table, mean and SD, per-exercise split, probe.
# FILE: evaluation/summarise.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""Aggregate the GAITEX neural folds: per-fold table, mean and SD, per-exercise split, probe."""
import glob, json, os
import numpy as np

OUT = '/downloads/gaitex_neural/results'
rows = [json.load(open(f)) for f in sorted(glob.glob(OUT + '/fold*.json'))]
rows.sort(key=lambda r: r['fold'])
keys = ['L2', 'L2_flat', 'L1', 'L2_rd', 'L2_rgs', 'L3', 'L3_rd', 'L3_rgs']
print('folds', len(rows))
print('%-5s %-10s %6s %6s %6s %6s %6s %6s %6s %6s %5s %5s' % ('fold', 'held', 'L2', 'L2flat', 'L1', 'L2_rd', 'L2_rgs', 'L3', 'L3_rd', 'L3_rgs', 'nL3', 'n'))
for r in rows:
    print('%-5d %-10s %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %5d %5d' % (
        r['fold'], r['held'], 100*r['L2'], 100*r['L2_flat'], 100*r['L1'],
        100*r.get('L2_rd', float('nan')), 100*r.get('L2_rgs', float('nan')),
        100*(r['L3'] or float('nan')), 100*(r.get('L3_rd') or float('nan')),
        100*(r.get('L3_rgs') or float('nan')), r['n_L3'], r['n_test']))
print()
summary = {}
for k in keys:
    v = [r[k] for r in rows if r.get(k) is not None]
    summary[k] = dict(mean=100*float(np.mean(v)), sd=100*float(np.std(v, ddof=1)), n=len(v),
                      min=100*float(np.min(v)), max=100*float(np.max(v)))
    print('%-8s mean %6.2f  sd %5.2f  min %6.2f  max %6.2f  folds %d' % (
        k, summary[k]['mean'], summary[k]['sd'], summary[k]['min'], summary[k]['max'], summary[k]['n']))
# leakage-free subject probe on pooled embeddings (each window embedded by a model that never saw its subject)
try:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.preprocessing import StandardScaler
    E, S = [], []
    for f in sorted(glob.glob(OUT + '/preds_f*.npz')):
        d = np.load(f, allow_pickle=True)
        E.append(d['emb']); S.append(d['subject'])
    E = np.concatenate(E); S = np.concatenate(S)
    Z = PCA(n_components=min(50, E.shape[1]), random_state=0).fit_transform(StandardScaler().fit_transform(E))
    sc = cross_val_score(LogisticRegression(max_iter=2000), Z, S,
                         cv=StratifiedKFold(5, shuffle=True, random_state=0), n_jobs=1)
    summary['probe'] = dict(mean=100*float(sc.mean()), sd=100*float(sc.std(ddof=1)),
                            chance=100.0/len(set(S)), n=int(len(S)))
    print('subject probe (PCA50+LR, 5-fold): %.2f +/- %.2f  chance %.2f  windows %d  subjects %d' % (
        100*sc.mean(), 100*sc.std(ddof=1), 100.0/len(set(S)), len(S), len(set(S))))
except Exception as e:
    print('probe failed:', e)
json.dump(summary, open(OUT + '/summary.json', 'w'), indent=1)
