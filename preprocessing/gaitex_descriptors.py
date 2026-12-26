# WHAT IT DOES: Shared descriptor + evaluation module for the cross-dataset comparison. One implementation of the per-window descriptors and of the leave-one-subject-out ExtraTrees protocol, so that every dataset in the comparison table
# FILE: preprocessing/gaitex_descriptors.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: python gaitex_descriptors.py EXERCISE FEATURES IMU OUT PAIR PAIRS SUBJECT TASK TREES WINDOWS ZSCORE
#
#!/usr/bin/env python3
"""Shared descriptor + evaluation module for the cross-dataset comparison.

One implementation of the per-window descriptors and of the leave-one-subject-out
ExtraTrees protocol, so that every dataset in the comparison table is scored by the
same code. Written for GAITEX and kept channel-agnostic so other quaternion IMU
datasets (PHYTMO, KneE-PAD exports) can be scored identically.

Descriptor definition (per window, per sensor, quaternion channels only)
  * orientation of the sensor relative to its own orientation at the first sample of
    the window, expressed as a rotation vector (axis * angle): mean, sd, min, max,
    range of each of the three components -> 15 features per sensor
  * angular speed |d q| / dt: mean, sd, max, p90 -> 4 features per sensor
  * for each sensor pair: relative angle time series -> mean, sd, min, max, range,
    plus the rate of change of the relative angle -> mean, sd, max (8 per pair)
  * window sample count and window duration (2 features, shared)

No resampling, no filtering, no smoothing, no channel selection, no scaling.
Window length is carried as a feature rather than normalised away.

CLI
  python gaitex_descriptors.py extract --imu CSV --windows CSV --out FEATURES.csv
  python gaitex_descriptors.py eval --features FEATURES.csv --task l2|flat4|l3|pair
                                   [--pair A,B] [--zscore] [--trees 500]
"""
import argparse, csv, math, sys
import numpy as np

# --- quaternion helpers -----------------------------------------------------
def qmul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return (aw*bx + ax*bw + ay*bz - az*by,
            aw*by - ax*bz + ay*bw + az*bx,
            aw*bz + ax*by - ay*bx + az*bw,
            aw*bw - ax*bx - ay*by - az*bz)

def qconj(q):
    return (-q[0], -q[1], -q[2], q[3])

def qrotvec(q):
    w = max(-1.0, min(1.0, q[3])); ang = 2.0*math.acos(w)
    s = math.sqrt(max(0.0, 1.0 - w*w))
    if s < 1e-9:
        return (0.0, 0.0, 0.0)
    k = ang/s
    return (q[0]*k, q[1]*k, q[2]*k)

def qangle(q):
    w = abs(max(-1.0, min(1.0, q[3])))
    return 2.0*math.acos(w)

def _stats(v):
    n = len(v); m = sum(v)/n; mn = min(v); mx = max(v)
    sd = math.sqrt(sum((x - m)**2 for x in v)/n) if n > 1 else 0.0
    return [m, sd, mn, mx, mx - mn]

def _p90(v):
    s = sorted(v); return s[min(len(s) - 1, int(0.9*(len(s) - 1)))]

# --- sensor discovery -------------------------------------------------------
COMPONENTS = ('QX', 'QY', 'QZ', 'QW')

def detect_sensors(header):
    """Map sensor name -> [QX,QY,QZ,QW] column indices from a wide header."""
    idx = {h: i for i, h in enumerate(header)}
    out = {}
    for h in header:
        for c in COMPONENTS:
            if h.endswith('_' + c):
                s = h[:-(len(c) + 1)]
                if all('%s_%s' % (s, k) in idx for k in COMPONENTS):
                    out[s] = [idx['%s_%s' % (s, k)] for k in COMPONENTS]
                break
    return out

# Default segment pairs, used when both sensors are present. Callers with a
# different sensor set pass their own pairs.
DEFAULT_PAIRS = [
    ('LowerLeg_Right', 'Foot_Right'), ('UpperLeg_Right', 'LowerLeg_Right'),
    ('Pelvis', 'UpperLeg_Right'), ('LowerLeg_Left', 'Foot_Left'),
    ('UpperLeg_Left', 'LowerLeg_Left'), ('Pelvis', 'UpperLeg_Left'),
    ('Sternum', 'Pelvis'),
]

def _match(sensors, name):
    """Resolve a canonical segment name to an actual sensor column group.

    Exact match first, then a suffix match so that prefixed sensor names
    (XSens_LowerLeg_Right, imu_LowerLeg_Right, ...) resolve to the same segment.
    """
    if name in sensors:
        return name
    for s in sensors:
        if s.endswith(name) or s.endswith('_' + name):
            return s
    return None

def _resolve_pairs(sensors, pairs=None):
    base = DEFAULT_PAIRS if pairs is None else pairs
    out = []
    for a, b in base:
        ra, rb = _match(sensors, a), _match(sensors, b)
        if ra and rb and ra != rb:
            out.append((ra, rb))
    return out

def descriptor_names(sensors, pairs):
    n = []
    for s in sensors:
        n += ['%s_rv%d_%s' % (s, c, k) for c in range(3) for k in ('mean', 'sd', 'min', 'max', 'range')]
        n += ['%s_omega_%s' % (s, k) for k in ('mean', 'sd', 'max', 'p90')]
    for a, b in pairs:
        n += ['%s__%s_ang_%s' % (a, b, k) for k in ('mean', 'sd', 'min', 'max', 'range')]
        n += ['%s__%s_rate_%s' % (a, b, k) for k in ('mean', 'sd', 'max')]
    return n + ['n_samples', 'duration_s']

# --- descriptor computation -------------------------------------------------
def window_descriptors(t, Q, lo, hi, sensors, pairs):
    """Q: list (per row) of dict sensor -> (qx,qy,qz,qw). Returns (features, n) or (None, n)."""
    ii = [i for i, x in enumerate(t) if lo <= x < hi]
    if len(ii) < 5:
        return None, len(ii)
    f = []
    for s in sensors:
        q0c = qconj(Q[ii[0]][s])
        rv = [qrotvec(qmul(q0c, Q[i][s])) for i in ii]
        for c in range(3):
            f += _stats([r[c] for r in rv])
        sp = []
        for a, b in zip(ii, ii[1:]):
            dt = t[b] - t[a]
            if dt > 0:
                sp.append(qangle(qmul(qconj(Q[a][s]), Q[b][s]))/dt)
        f += [sum(sp)/len(sp), _stats(sp)[1], max(sp), _p90(sp)] if sp else [0.0, 0.0, 0.0, 0.0]
    for a, b in pairs:
        ang, rate = [], []
        for i, j in zip(ii, ii[1:]):
            rel = qmul(qconj(Q[i][a]), Q[i][b]); ang.append(qangle(rel))
            dt = t[j] - t[i]
            if dt > 0:
                rel2 = qmul(qconj(Q[j][a]), Q[j][b])
                rate.append(qangle(qmul(qconj(rel), rel2))/dt)
        f += _stats(ang or [0.0])
        f += [sum(rate)/len(rate), _stats(rate)[1], max(rate)] if rate else [0.0, 0.0, 0.0]
    f += [len(ii), t[ii[-1]] - t[ii[0]]]
    return f, len(ii)

def load_wide_csv(path):
    """Read a wide time + sensor CSV. Returns (time list, per-row quaternion dicts, sensors)."""
    with open(path, newline='') as fh:
        rd = csv.reader(fh); header = next(rd)
        sensors = detect_sensors(header)
        if not sensors:
            raise SystemExit('no QX/QY/QZ/QW sensor columns found in %s' % path)
        cols = list(sensors.items())
        t, Q = [], []
        for row in rd:
            if len(row) < len(header):
                continue
            t.append(float(row[0]))
            Q.append({s: tuple(float(row[c]) for c in cs) for s, cs in cols})
    return t, Q, list(sensors)

def load_windows(path, label_col='label', start_col='temporal_segment_start_[s]',
                 end_col='temporal_segment_end_[s]'):
    with open(path, newline='') as fh:
        rows = list(csv.DictReader(fh))
    return [(r[label_col], float(r[start_col]), float(r[end_col])) for r in rows]

# --- evaluation -------------------------------------------------------------
def _zscore_per_subject(X, groups):
    Xz = X.copy()
    for g in np.unique(groups):
        m = groups == g
        mu = Xz[m].mean(0); sd = Xz[m].std(0); sd[sd < 1e-9] = 1.0
        Xz[m] = (Xz[m] - mu)/sd
    return Xz

def loso_extra_trees(X, y, groups, trees=500, seed=0, zscore=False, mask=None):
    """Leave-one-subject-out ExtraTrees. Returns per-fold dicts."""
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import balanced_accuracy_score, accuracy_score
    from sklearn.model_selection import LeaveOneGroupOut
    if mask is not None:
        X, y, groups = X[mask], y[mask], groups[mask]
    if zscore:
        X = _zscore_per_subject(X, groups)
    out = []
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        if len(set(y[tr])) < 2:
            continue
        m = ExtraTreesClassifier(n_estimators=trees, random_state=seed, n_jobs=1)
        m.fit(X[tr], y[tr]); p = m.predict(X[te])
        out.append(dict(fold=str(groups[te][0]), n_test=int(len(te)),
                        n_train=int(len(tr)), n_classes=int(len(set(y[tr]))),
                        balanced_accuracy=float(balanced_accuracy_score(y[te], p)),
                        accuracy=float(accuracy_score(y[te], p))))
    return out

def summarise(per_fold, name=''):
    ba = [f['balanced_accuracy'] for f in per_fold]
    return dict(name=name, folds=len(per_fold), ba_mean=float(np.mean(ba)),
                ba_sd=float(np.std(ba)), acc_mean=float(np.mean([f['accuracy'] for f in per_fold])),
                per_fold=per_fold)

# --- CLI --------------------------------------------------------------------
def _load_features(path):
    with open(path, newline='') as fh:
        rows = list(csv.DictReader(fh))
    meta = ('window_id', 'subject', 'exercise', 'label', 'rep', 'fold')
    feat = [c for c in rows[0] if c not in meta]
    X = np.array([[float(r[c]) for c in feat] for r in rows])
    subj = np.array([r['subject'] for r in rows])
    # labels may be prefixed with the exercise (rd_correct, rgs_stork, ng_v0)
    lab = np.array([r['label'].split('_', 1)[1] if '_' in r['label'] else r['label'] for r in rows])
    return X, subj, lab, feat

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('extract'); e.add_argument('--imu', required=True)
    e.add_argument('--windows', required=True); e.add_argument('--out', required=True)
    e.add_argument('--subject', default=''); e.add_argument('--exercise', default='')
    e.add_argument('--pairs', default='')
    v = sub.add_parser('eval'); v.add_argument('--features', required=True)
    v.add_argument('--task', required=True, choices=['l2', 'flat4', 'l3', 'pair'])
    v.add_argument('--pair', default=''); v.add_argument('--zscore', action='store_true')
    v.add_argument('--trees', type=int, default=500); v.add_argument('--out', default='')
    a = ap.parse_args(argv)

    if a.cmd == 'extract':
        t, Q, sensors = load_wide_csv(a.imu)
        pairs = None
        if a.pairs:
            pairs = [tuple(p.split(':')) for p in a.pairs.split(',')]
        pairs = _resolve_pairs(sensors, pairs)
        names = descriptor_names(sensors, pairs)
        rows = []
        for k, (label, lo, hi) in enumerate(load_windows(a.windows)):
            f, n = window_descriptors(t, Q, lo, hi, sensors, pairs)
            if f is None:
                print('skipped window %d (%d samples)' % (k, n), file=sys.stderr); continue
            rows.append([a.subject, a.exercise, label, k] + f)
        with open(a.out, 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['subject', 'exercise', 'label', 'rep'] + names)
            w.writerows(rows)
        print('wrote %s: %d windows x %d features' % (a.out, len(rows), len(names)))

    else:
        X, subj, lab, feat = _load_features(a.features)
        err = lab != 'correct'
        results = []
        if a.task == 'l2':
            results.append(summarise(loso_extra_trees(X, (lab != 'correct').astype(int), subj,
                                                      a.trees, zscore=a.zscore), 'L2 correct-vs-error (2 cls)'))
        elif a.task == 'flat4':
            y = np.array([sorted(set(lab)).index(x) for x in lab])
            results.append(summarise(loso_extra_trees(X, y, subj, a.trees, zscore=a.zscore),
                                     'flat multi-class (%d cls)' % len(set(lab))))
        elif a.task == 'l3':
            cls = sorted(set(lab[err]))
            y = np.array([cls.index(x) if x in cls else 0 for x in lab])
            results.append(summarise(loso_extra_trees(X, y, subj, a.trees, zscore=a.zscore, mask=err),
                                     'L3 error-type given error (%d cls)' % len(set(lab[err]))))
        else:
            a1, b1 = a.pair.split(',')
            mask = np.isin(lab, [a1, b1])
            y = np.isin(lab, [b1]).astype(int)
            results.append(summarise(loso_extra_trees(X, y, subj, a.trees, zscore=a.zscore, mask=mask),
                                     'L3 %s-vs-%s (2 cls)' % (a1, b1)))
        for r in results:
            print('%-40s folds=%2d  BA %.4f sd %.4f  acc %.4f' %
                  (r['name'], r['folds'], r['ba_mean'], r['ba_sd'], r['acc_mean']))
        if a.out:
            import json; json.dump(results, open(a.out, 'w'), indent=1)

if __name__ == '__main__':
    main()
