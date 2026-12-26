# WHAT IT DOES: Consolidated GAITEX table: neural arm and descriptor arm on the same derived channels.
# FILE: evaluation/make_table.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: /downloads/gaitex_neural/RESULTS_GAITEX_derived.csv; /downloads/gaitex_neural/RESULTS_GAITEX_derived.md
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""Consolidated GAITEX table: neural arm and descriptor arm on the same derived channels."""
import csv, glob, json
import numpy as np
from sklearn.metrics import balanced_accuracy_score

OUT = '/downloads/gaitex_neural/results'
CAVEAT = ("The inertial channels are derived from orientation rather than measured: turn rate is a "
          "differentiated orientation, and linear acceleration is not recoverable from orientation at all, so the "
          "accelerometer slots carry a gravity projection, a re-parameterisation of the quaternion rather than new "
          "information. This arm tests transfer of the pipeline, not of the sensing modality. It cannot support any "
          "sentence about accelerometer or gyroscope sensing, nor any clinical claim: the labels are instructed "
          "imitations from 19 healthy volunteers, one session per subject.")

neural = [json.load(open(f)) for f in sorted(glob.glob(OUT + '/fold*.json'))]
neural.sort(key=lambda r: r['fold'])
flat8, flat_rd, flat_rgs = [], [], []
for f in sorted(glob.glob(OUT + '/preds_f*.npz')):
    d = np.load(f, allow_pickle=True)
    p4 = d['probs4']; y = d['y']; ex = d['ex']
    pred = p4.argmax(1)
    wrong = y != 0
    pw = (pred % 4) != 0
    flat8.append(balanced_accuracy_score(ex * 4 + y, pred))
    for lst, sel in ((flat_rd, ex == 0), (flat_rgs, ex == 1)):
        if sel.sum() > 8:
            lst.append(balanced_accuracy_score(wrong[sel], pw[sel]))
for r, f8 in zip(neural, flat8):
    r['flat8'] = f8
for i, r in enumerate(neural):
    if i < len(flat_rd):
        r['L2_flat_rd'] = flat_rd[i]
    if i < len(flat_rgs):
        r['L2_flat_rgs'] = flat_rgs[i]

json.dump(neural, open(OUT + '/folds_augmented.json', 'w'), indent=1)
desc = json.load(open(OUT + '/descriptor_folds.json'))
desc.sort(key=lambda r: r['fold'])

def ms(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    return (100*np.mean(v), 100*np.std(v, ddof=1), len(v)) if v else (float('nan'), float('nan'), 0)

ROWS = [
    ('L2 correct vs error, binary head', 'L2', 'L2'),
    ('L2 correct vs error, flat-collapsed', 'L2_flat', 'L2_flatc'),
    ('flat, 8 classes', 'flat8', 'flat'),
    ('L3 error type, 3-way on wrong windows', 'L3', 'L3'),
    ('rd: L2 flat-collapsed', 'L2_flat_rd', 'L2_rd'),
    ('rgs: L2 flat-collapsed', 'L2_flat_rgs', 'L2_rgs'),
    ('rd: L3 3-way', 'L3_rd', 'L3_rd'),
    ('rgs: L3 3-way', 'L3_rgs', 'L3_rgs'),
    ('L1 exercise (saturated, no information)', 'L1', None),
]
lines = []
lines.append('# GAITEX: her network and the descriptor arm on derived pseudo-inertial channels\n')
lines.append('Leave-one-subject-out, 19 folds (hans performed resisted dorsiflexion only, so rgs has 18). '
             'Balanced accuracy in %, mean +/- SD across folds, with the fold count.\n')
lines.append('> ' + CAVEAT + '\n')
lines.append('| metric | her network | descriptor arm (ExtraTrees 500) |')
lines.append('|---|---|---|')
for name, kn, kd in ROWS:
    a = ms(neural, kn)
    b = ms(desc, kd) if kd else (float('nan'), float('nan'), 0)
    fa = '%.2f +/- %.2f (n=%d)' % a if a[2] else 'not computed'
    fb = '%.2f +/- %.2f (n=%d)' % b if b[2] else 'not applicable'
    lines.append('| %s | %s | %s |' % (name, fa, fb))
probe = json.load(open(OUT + '/summary.json')).get('probe')
if probe:
    lines.append('| subject-identity probe (PCA50 + LR, 5-fold, leakage-free embeddings) | '
                 '%.2f +/- %.2f (chance %.2f) | not computed on descriptors here |' % (
                     probe['mean'], probe['sd'], probe['chance']))
lines.append('')
lines.append('Underpowered, stated plainly: each fold holds out one subject, 160-344 windows, and the L3 rows rest on '
             '120-260 wrong windows per fold. The rd L3 spread from 37.5 to 100 and SDs of 10-23 points are what that '
             'sample size produces; no single fold number should be quoted. The two arms use identical folds and '
             'identical windows; they differ only in estimator, so the comparison is like for like.\n')
lines.append('Derivation, in full, in cache_provenance.json and the header of derive_cache.py: turn rate = '
             '2*vec(q^-1 dq/dt) in deg/s from central differences with a 5-sample moving average; the acceleration '
             'slots are R(q)^T g in g units (a unit vector); native 100 Hz, no resampling of the series; four '
             'sub-windows per repetition at 50% overlap, each Fourier-resampled to 50 samples; 5,936 windows from '
             '1,484 repetitions, 10 annotated rows too short to window, none dropped for a sampling gap.\n')
open('/downloads/gaitex_neural/RESULTS_GAITEX_derived.md', 'w').write('\n'.join(lines))

with open('/downloads/gaitex_neural/RESULTS_GAITEX_derived.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['arm', 'fold', 'held_out', 'n_test', 'L2_binary', 'L2_flatcollapsed', 'flat8', 'L3', 'L3_rd', 'L3_rgs', 'L1'])
    for r in neural:
        w.writerow(['neural', r['fold'], r['held'], r['n_test'], '%.4f' % r['L2'], '%.4f' % r['L2_flat'],
                    '%.4f' % r.get('flat8', float('nan')), '%.4f' % (r['L3'] or float('nan')),
                    '%.4f' % (r.get('L3_rd') or float('nan')), '%.4f' % (r.get('L3_rgs') or float('nan')),
                    '%.4f' % r['L1']])
    for r in desc:
        w.writerow(['descriptor', r['fold'], r['held'], r['n_test'], '%.4f' % r['L2_bin'],
                    '%.4f' % r['L2_flatc'], '%.4f' % r['flat'], '%.4f' % r.get('L3', float('nan')),
                    '%.4f' % r.get('L3_rd', float('nan')), '%.4f' % r.get('L3_rgs', float('nan')), ''])
print('\n'.join(lines))
