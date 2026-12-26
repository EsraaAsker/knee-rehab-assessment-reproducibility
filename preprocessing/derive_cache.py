# WHAT IT DOES: GAITEX -> derived pseudo-inertial channels -> per-repetition window cache. WHY THIS FILE EXISTS GAITEX ships 9 Xsens IMUs of ORIENTATION ONLY (37 columns: time + 9 x 4 quaternion components). Her network consumes acceler
# FILE: preprocessing/derive_cache.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: /downloads/gaitex_neural/cache_provenance.json
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""GAITEX -> derived pseudo-inertial channels -> per-repetition window cache.

WHY THIS FILE EXISTS
GAITEX ships 9 Xsens IMUs of ORIENTATION ONLY (37 columns: time + 9 x 4 quaternion
components). Her network consumes acceleration and turn rate, six channels per sensor.
So the six channels per sensor are DERIVED here from the quaternions. This derivation is
the main caveat on any number produced from this cache:

  * TURN RATE (3 per sensor, deg/s). omega = 2 * vec( q^-1 (x) dq/dt ), i.e. the body-frame
    angular velocity obtained by differentiating the measured orientation. This is a real
    angular rate: the Xsens orientation is itself a fusion estimate at 100 Hz, so this is
    close to what the device's own gyroscope would report, up to differentiation noise and
    the smoothing below. Central differences, then a 5-sample (0.05 s) moving average.

  * LINEAR ACCELERATION IS NOT RECOVERABLE FROM ORIENTATION. With no position, no force
    measurement and no translational kinematics, the only thing that can be synthesised is
    the gravity direction expressed in the segment frame, a = R(q)^T * g, with
    g = (0, 0, -9.81) m/s^2 in the world frame and the result divided by 9.81 to give
    units of g. This is a UNIT VECTOR: it is a re-parameterisation of the quaternion, not
    new information. What the network receives in the accelerometer slots is therefore a
    gravity projection, not a measured acceleration.

  Consequence, and it is the sentence that belongs next to every number from this arm:
  this tests transfer of the PIPELINE, not of the sensing modality. It cannot support any
  claim about accelerometer or gyroscope sensing.

OTHER STATED ASSUMPTIONS
  * Sampling: native 100 Hz, no resampling of the time series. dt is read from the file's
    own time column; a window is excluded if any consecutive dt inside it exceeds 0.02 s
    (i.e. a dropped sample), and the excluded count is reported.
  * Quaternions: normalised; sign continuity enforced (q and -q are the same rotation, so
    each sample is flipped to keep the dot product with its predecessor positive). No other
    filtering of orientation. No gap filling, no interpolation across samples.
  * Sensor frame: the segment-registered files are used, so orientations are already
    aligned to OpenSim segment frames by the authors' T-pose calibration; the known raw-file
    180-degree mounting error and uncompensated heading offsets do not apply.
  * World frame: Xsens world Z-up is assumed for the gravity vector; a sign convention
    error here would only flip a channel's sign, which the per-channel normalisation and
    the convolutions absorb, and it would not change the information content (see above).
  * Windowing: four sub-windows at 50 % overlap per repetition (window = L/2.5, hop = L/5),
    each Fourier-resampled to 50 samples, the same construction the PHYTMO port used for a
    100 Hz source. Repetition boundaries are the dataset's own per-repetition annotations.
"""
import json, os, sys
import numpy as np

RAW = '/tmp/gx/out'
OUT = '/downloads/gaitex_neural/cache'
FS_NOMINAL = 100.0
NSUB = 50          # samples per sub-window after resampling
MAXDT = 0.02       # a gap larger than this inside a window excludes the window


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
    """Rotation matrix (world->? ) for each sample: R maps body vectors to world."""
    w, x, y, z = q[:, 3], q[:, 0], q[:, 1], q[:, 2]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2*(y*y + z*z); R[:, 0, 1] = 2*(x*y - z*w);     R[:, 0, 2] = 2*(x*z + y*w)
    R[:, 1, 0] = 2*(x*y + z*w);     R[:, 1, 1] = 1 - 2*(x*x + z*z); R[:, 1, 2] = 2*(y*z - x*w)
    R[:, 2, 0] = 2*(x*z - y*w);     R[:, 2, 1] = 2*(y*z + x*w);     R[:, 2, 2] = 1 - 2*(x*x + y*y)
    return R


def fourier_resample(x, n):
    """Match scipy.signal.resample for a real signal: FFT, truncate/pad spectrum, inverse."""
    m = x.shape[-1]
    if m == n:
        return x.copy()
    X = np.fft.rfft(x, axis=-1)
    Y = np.zeros(x.shape[:-1] + (n // 2 + 1,), dtype=complex)
    k = min(m // 2 + 1, n // 2 + 1)
    Y[..., :k] = X[..., :k]
    if n < m:
        Y[..., k-1] *= 2 if (m % 2 == 0) else 1
    else:
        pass
    if n > m and m % 2 == 0:
        Y[..., m//2] *= 0.5
    return np.fft.irfft(Y, n=n, axis=-1) * (n / m)


def derive(meta, arr):
    """arr: [n, 1+4*nsens] float32 -> channels [6*nsens, n] float32 + diagnostics."""
    n_sens = len(meta['sensors'])
    t = arr[:, 0].astype(np.float64)
    Q = arr[:, 1:].astype(np.float64).reshape(len(arr), n_sens, 4)
    # normalise + sign continuity
    norm = np.linalg.norm(Q, axis=2, keepdims=True)
    bad = (norm[:, :, 0] < 1e-6).sum()
    Q = Q / np.maximum(norm, 1e-9)
    for k in range(n_sens):
        for i in range(1, len(Q)):
            if np.dot(Q[i, k], Q[i-1, k]) < 0:
                Q[i, k] = -Q[i, k]
    dt = np.diff(t)
    dt_safe = np.maximum(dt, 1e-6)
    chans = []
    for k in range(n_sens):
        q = Q[:, k]
        # body-frame angular velocity: 2 * vec(q^-1 (x) dq/dt), central differences
        dq = np.empty_like(q)
        dq[1:-1] = (q[2:] - q[:-2]) / (2 * dt_safe[1:, None])
        dq[0] = (q[1] - q[0]) / dt_safe[0]
        dq[-1] = (q[-1] - q[-2]) / dt_safe[-1]
        w = 2 * qmul(qconj(q), dq)[:, :3]
        w = np.degrees(w)
        # 5-sample moving average (0.05 s) to suppress differentiation noise
        kern = np.ones(5) / 5.0
        w = np.stack([np.convolve(w[:, c], kern, mode='same') for c in range(3)], 1)
        # gravity projection in the segment frame, in g units
        R = quat_to_R(q)
        gw = np.array([0.0, 0.0, -1.0])            # unit gravity direction, world Z up
        a = np.einsum('nij,j->ni', R, gw)          # R^T g == row-wise dot of columns
        chans.append(np.concatenate([a, w], 1))    # [n, 6]
    X = np.concatenate(chans, 1).T.astype(np.float32)   # [6*nsens, n]
    diag = dict(n_samples=int(len(t)), n_sens=n_sens, bad_norm=int(bad),
                dt_min=float(dt.min()), dt_med=float(np.median(dt)), dt_max=float(dt.max()),
                gap_samples=int((dt > MAXDT).sum()))
    return X, t, diag


def windows(X, t, lo, hi, kw=4):
    i0, i1 = np.searchsorted(t, lo), np.searchsorted(t, hi)
    if i1 - i0 < 30:
        return [], 'short'
    seg = X[:, i0:i1]
    d = np.diff(t[i0:i1])
    if len(d) and d.max() > MAXDT:
        return [], 'gap'
    L = seg.shape[1]
    w = L / (1 + (kw - 1) * .5)
    st = w * .5
    out = []
    for k in range(kw):
        a = int(round(k * st)); b = int(round(k * st + w))
        piece = seg[:, a:b].astype(np.float64)
        if piece.shape[1] < 8:
            return [], 'short'
        out.append(fourier_resample(piece, NSUB).astype(np.float32))
    return out, 'ok'


def main():
    os.makedirs(OUT, exist_ok=True)
    prov = dict(source='GAITEX v1.0.0 (Zenodo 10.5281/zenodo.15729056)',
                stream='xsens_imu_data_segment_registered_*.csv (orientation only)',
                derivation='turn rate = 2*vec(q^-1 dq/dt) deg/s, central diff + 5-sample MA; '
                           'acceleration slots = R(q)^T g in g units, a gravity projection, '
                           'NOT a measured acceleration',
                fs=FS_NOMINAL, n_sub=NSUB, max_dt=MAXDT, trials={})
    files = sorted(f[:-5] for f in os.listdir(RAW) if f.endswith('.json'))
    tot_w = 0; excl = {}
    for tag in files:
        meta = json.load(open(os.path.join(RAW, tag + '.json')))
        arr = np.fromfile(os.path.join(RAW, tag + '.f32'), dtype=np.float32)
        arr = arr.reshape(-1, 1 + 4 * len(meta['sensors']))
        X, t, diag = derive(meta, arr)
        wins, labs, reps = [], [], []
        nexc = {}
        for i, wd in enumerate(meta['windows']):
            ws, why = windows(X, t, wd['start'], wd['end'])
            if not ws:
                nexc[why] = nexc.get(why, 0) + 1
                continue
            wins.extend(ws); labs.extend([wd['label']] * len(ws)); reps.extend([i] * len(ws))
        if not wins:
            prov['trials'][tag] = dict(status='no_windows', **diag); continue
        np.savez_compressed(os.path.join(OUT, tag + '.npz'),
                            X=np.stack(wins).astype(np.float32),
                            label=np.array(labs), rep=np.array(reps),
                            exercise=meta['exercise'], subject=meta['subject'],
                            sensors=np.array(meta['sensors']))
        tot_w += len(wins)
        prov['trials'][tag] = dict(status='ok', n_windows=len(wins), n_reps=len(set(reps)),
                                   excluded=nexc, **diag)
        for k, v in nexc.items():
            excl[k] = excl.get(k, 0) + v
        print(tag, 'windows', len(wins), 'reps', len(set(reps)), 'excl', nexc, diag['dt_med'], flush=True)
    prov['total_windows'] = tot_w
    prov['excluded_reps'] = excl
    json.dump(prov, open('/downloads/gaitex_neural/cache_provenance.json', 'w'), indent=1)
    print('TOTAL windows', tot_w, 'excluded', excl)


if __name__ == '__main__':
    main()
