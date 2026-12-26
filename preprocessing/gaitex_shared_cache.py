# WHAT IT DOES: GAITEX -> shared derived representation -> per-repetition window cache. Same shared space as the KneE-PAD side: per sensor 6 channels = gravity direction (3, unit vector) + turn rate (3, deg/s). GAITEX measures neither, 
# FILE: preprocessing/gaitex_shared_cache.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# ENVIRONMENT: GAITEX_EXERCISES
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""GAITEX -> shared derived representation -> per-repetition window cache.

Same shared space as the KneE-PAD side: per sensor 6 channels = gravity direction (3,
unit vector) + turn rate (3, deg/s). GAITEX measures neither, so both are derived from the
segment-registered orientation stream:

  turn rate   omega = 2 * vec(q^-1 dq/dt), central differences, 5-sample (0.05 s) moving
              average. A differentiated orientation, not a measured gyroscope.
  gravity     a = R(q)^T g with g = (0,0,-1), i.e. the gravity direction in the segment
              frame. A unit vector: a re-parameterisation of the quaternion, not a
              measured acceleration.

Only the 4 paired segments are kept (see SENSOR_PAIRS.md): UpperLeg_Right -> thigh_R,
LowerLeg_Right -> shin_R, UpperLeg_Left -> thigh_L, LowerLeg_Left -> shin_L.

Windowing and label collapse are identical to the KneE-PAD side and to the delivered
GAITEX arm: four sub-windows at 50 % overlap per repetition (window = L/2.5, hop = L/5),
Fourier-resampled to 50 samples; correct variant = 0, every error variant = 1. Every
distinct source label seen is written to provenance so the collapse can be checked.
"""
import csv, glob, json, os, sys, zipfile
import numpy as np

RAW = '/downloads/gaitex_raw'
OUT = '/downloads/release/cache_gaitex'
SENSORS = [('UpperLeg_Right', 'thigh_R'), ('LowerLeg_Right', 'shin_R'),
           ('UpperLeg_Left', 'thigh_L'), ('LowerLeg_Left', 'shin_L')]
ALIAS = {'LowerLeg_Right': 'Prop1'}
NSUB = 50
MAXDT = 0.02
# ng (normal gait) and gwo (gait with knee orthosis) are gait CONDITIONS, not execution
# quality judgements. They are excluded by default and switchable, not rebuilt:
#   GAITEX_EXERCISES=rd,rgs,ng,gwo python3 gaitex_shared_cache.py
exercises_env = os.environ.get('GAITEX_EXERCISES', 'rd,rgs')
EXERCISES = tuple(x.strip() for x in exercises_env.split(',') if x.strip())


def qmul(a, b):
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw*bx + ax*bw + ay*bz - az*by,
                     aw*by - ax*bz + ay*bw + az*bx,
                     aw*bz + ax*by - ay*bx + az*bw,
                     aw*bw - ax*bx - ay*by - az*bz], -1)


def qconj(q):
    return np.concatenate([-q[..., :3], q[..., 3:4]], -1)


def quat_to_R(q):
    w, x, y, z = q[:, 3], q[:, 0], q[:, 1], q[:, 2]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2*(y*y + z*z); R[:, 0, 1] = 2*(x*y - z*w);     R[:, 0, 2] = 2*(x*z + y*w)
    R[:, 1, 0] = 2*(x*y + z*w);     R[:, 1, 1] = 1 - 2*(x*x + z*z); R[:, 1, 2] = 2*(y*z - x*w)
    R[:, 2, 0] = 2*(x*z - y*w);     R[:, 2, 1] = 2*(y*z + x*w);     R[:, 2, 2] = 1 - 2*(x*x + y*y)
    return R


def fourier_resample(x, n):
    m = x.shape[-1]
    if m == n:
        return x.copy()
    X = np.fft.rfft(x, axis=-1)
    Y = np.zeros(x.shape[:-1] + (n // 2 + 1,), dtype=complex)
    k = min(m // 2 + 1, n // 2 + 1)
    Y[..., :k] = X[..., :k]
    if n < m:
        Y[..., k-1] *= 2 if (m % 2 == 0) else 1
    if n > m and m % 2 == 0:
        Y[..., m//2] *= 0.5
    return np.fft.irfft(Y, n=n, axis=-1) * (n / m)


def derive(t, Q):
    dt = np.diff(t); dt_safe = np.maximum(dt, 1e-6)
    chans = []
    for k in range(Q.shape[1]):
        q = Q[:, k]
        norm = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.maximum(norm, 1e-9)
        for i in range(1, len(q)):
            if np.dot(q[i], q[i-1]) < 0:
                q[i] = -q[i]
        dq = np.empty_like(q)
        dq[1:-1] = (q[2:] - q[:-2]) / (2 * dt_safe[1:, None])
        dq[0] = (q[1] - q[0]) / dt_safe[0]
        dq[-1] = (q[-1] - q[-2]) / dt_safe[-1]
        w = np.degrees(2 * qmul(qconj(q), dq)[:, :3])
        kern = np.ones(5) / 5.0
        w = np.stack([np.convolve(w[:, c], kern, mode='same') for c in range(3)], 1)
        R = quat_to_R(q)
        a = np.einsum('nij,j->ni', R, np.array([0.0, 0.0, -1.0]))
        chans.append(np.concatenate([a, w], 1))
    return np.concatenate(chans, 1).T.astype(np.float32)


def windows(X, t, lo, hi, kw=4):
    i0, i1 = np.searchsorted(t, lo), np.searchsorted(t, hi)
    if i1 - i0 < 30:
        return [], 'short'
    seg = X[:, i0:i1]
    d = np.diff(t[i0:i1])
    if len(d) and d.max() > MAXDT:
        return [], 'gap'
    L = seg.shape[1]
    w = L / (1 + (kw - 1) * .5); st = w * .5
    out = []
    for k in range(kw):
        a = int(round(k * st)); b = int(round(k * st + w))
        piece = seg[:, a:b].astype(np.float64)
        if piece.shape[1] < 8:
            return [], 'short'
        out.append(fourier_resample(piece, NSUB).astype(np.float32))
    return out, 'ok'


def _read_lines(path):
    """GAITEX stores each trial entry as a nested ZIP (method=store) around the CSV."""
    with open(path, 'rb') as fh:
        magic = fh.read(2)
    if magic == b'PK':
        # GAITEX ships each trial as a STREAMING zip local header (flag 8, sizes
        # 0xFFFFFFFF, no central directory), so zipfile cannot open it: skip the header
        # and the payload is the stored CSV itself.
        import struct
        b = open(path, 'rb').read()
        if b.find(b'PK\x05\x06') >= 0:
            with zipfile.ZipFile(path) as z:
                name = [n for n in z.namelist() if n.lower().endswith('.csv')][0]
                return z.read(name).decode('utf-8', 'replace').splitlines()
        nl, el = struct.unpack('<HH', b[26:30])
        return b[30 + nl + el:].decode('utf-8', 'replace').splitlines()
    return open(path, encoding='utf-8', errors='replace').read().splitlines()


def load_trial(path):
    if True:
        r = csv.reader(_read_lines(path)); hdr = next(r)
        idx = {h: i for i, h in enumerate(hdr)}
        cols = {}
        for name, _ in SENSORS:
            g = name if 'XSens_%s_QX' % name in idx else ALIAS.get(name, name)
            cols[name] = [idx['XSens_%s_Q%s' % (g, c)] for c in 'XYZW']
        t = []; Q = []
        for row in r:
            if len(row) < 20:
                continue
            t.append(float(row[0]))
            Q.append([tuple(float(row[c]) for c in cols[n]) for n, _ in SENSORS])
    return np.array(t), np.array(Q)


def main():
    os.makedirs(OUT, exist_ok=True)
    prov = dict(source='GAITEX v1.0.0 (Zenodo 10.5281/zenodo.15729056), CC BY 4.0',
                stream='xsens_imu_data_segment_registered_*.csv (orientation only)',
                derivation='turn rate = 2*vec(q^-1 dq/dt) deg/s, central diff + 5-sample MA; '
                           'gravity = R(q)^T g, a unit vector, not a measured acceleration',
                sensors=[s for _, s in SENSORS], n_sub=NSUB, max_dt=MAXDT,
                labels_seen={}, trials={})
    tot = 0
    for ex in EXERCISES:
        for f in sorted(glob.glob(os.path.join(RAW, 'xsens_imu_data_segment_registered_*_%s.csv' % ex))):
            subj = os.path.basename(f).replace('xsens_imu_data_segment_registered_', '').replace('_%s.csv' % ex, '')
            ts = os.path.join(RAW, 'timestamps_%s_%s.csv' % (subj, ex))
            if not os.path.exists(ts):
                ts = glob.glob(os.path.join(RAW, '**', 'timestamps_%s.csv' % ex), recursive=True)
                ts = ts[0] if ts else None
            if ts is None:
                print('no timestamps for', ex); continue
            t, Q = load_trial(f)
            X = derive(t, Q)
            for k, row in enumerate(csv.DictReader(_read_lines(ts))):
                try:
                    lo = float(row['temporal_segment_start_[s]']); hi = float(row['temporal_segment_end_[s]'])
                except (TypeError, ValueError):
                    prov['trials']['%s_%s_%d' % (subj, ex, k)] = dict(status='no_bounds')
                    continue
                lab = row.get('label', '')
                prov['labels_seen'][lab] = prov['labels_seen'].get(lab, 0) + 1
                wrong = 0 if 'cor' in lab.lower() else 1
                ws, why = windows(X, t, lo, hi)
                if not ws:
                    prov['trials']['%s_%s_%d' % (subj, ex, k)] = dict(status=why)
                    continue
                np.savez_compressed(os.path.join(OUT, '%s_%s_%d.npz' % (subj, ex, k)),
                                    X=np.stack(ws).astype(np.float32),
                                    wrong=np.array([wrong], dtype=np.int8),
                                    exercise=ex, subject=subj, label=lab,
                                    sensors=np.array([s for _, s in SENSORS]))
                tot += 1
                prov['trials']['%s_%s_%d' % (subj, ex, k)] = dict(status='ok', label=lab, wrong=wrong)
            print(subj, ex, 'reps so far', tot, flush=True)
    prov['total_reps'] = tot
    json.dump(prov, open(os.path.join(OUT, 'provenance.json'), 'w'), indent=1)
    print('TOTAL', tot)


if __name__ == '__main__':
    main()
