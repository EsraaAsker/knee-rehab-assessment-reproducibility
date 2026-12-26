# WHAT IT DOES: PHYTMO -> per-repetition window cache. Segmentation ------------ PHYTMO ships series (~42 s), not repetitions. Repetition boundaries are taken from the optical reference: the knee angle between the thigh and shin rigid b
# FILE: preprocessing/make_cache.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""PHYTMO -> per-repetition window cache.

Segmentation
------------
PHYTMO ships series (~42 s), not repetitions.  Repetition boundaries are taken
from the optical reference: the knee angle between the thigh and shin rigid
bodies, minima of flexion (peaks of the negated, detrended angle).  A repetition
runs from the midpoint between two consecutive optical peaks to the next such
midpoint, with the series edges as the outer bounds.

The optical reference is used for BOUNDARIES ONLY.  It is never a model input.

Windows
-------
Each repetition is cut into four sub-windows at 50 % overlap
(window = L/2.5, hop = L/5), the same construction as the source model's four
sub-windows.  A PHYTMO repetition is ~1.3 s at 100 Hz, i.e. ~52 samples per
sub-window, which preserves the physical sub-window duration of the source
model's 593-sample windows at 148 Hz.

Channels
--------
Four sensors (Lshin, Lthigh, Rshin, Rthigh) at six channels each: gyroscope XYZ
(deg/s) and accelerometer XYZ (g).  Magnetometer dropped.  24 channels.

Clock alignment
---------------
The four sensors run on independent clocks, so they are combined BY SAMPLE
INDEX and never by the time column.  Only the first sensor's time column is used
to convert seconds to sample indices.  The optical-to-IMU offset of each series
is estimated once by cross-correlating the optical shin angular speed with the
Lshin gyroscope magnitude on a 0.1 s grid, and the optical boundary times are
shifted by that lag before being converted to indices.

Output: one .npz per series in <out>/<SERIES>.npz with
    X        float32 [n_windows, 24, n_samples]
    label    int8    0 = correct (P0), 1 = wrong (P1)
    exercise 'SQT' | 'KFE'
    subject  e.g. 'A01'
    series   e.g. 'A01SQT0_1'
    xcorr, lag
"""
import os
import re
import sys
import glob
import time

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, resample

import opt_io
import quatlib

SENSORS = ['Lshin', 'Lthigh', 'Rshin', 'Rthigh']


def qconj(q):
    return np.concatenate([-q[..., :3], q[..., 3:4]], axis=-1)


def fill(q):
    q = pd.DataFrame(q).ffill().bfill().values
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def knee(qp, qd):
    rel = quatlib.qmul(qconj(qp), qd)
    return 2 * np.degrees(np.arctan2(np.linalg.norm(rel[:, :3], axis=1), np.abs(rel[:, 3])))


def peaks(ang, fs):
    a = -ang
    k = max(3, int(fs * 0.4))
    a = a - np.convolve(a, np.ones(k) / k, mode='same')
    p, _ = find_peaks(a, distance=int(0.8 * fs),
                      prominence=max(np.percentile(a, 60) - np.percentile(a, 10), 1e-6))
    return p


def angspeed(q, t):
    rel = quatlib.qmul(qconj(q[:-1]), q[1:])
    ang = 2 * np.degrees(np.arctan2(np.linalg.norm(rel[:, :3], axis=1), np.abs(rel[:, 3])))
    return np.concatenate([[0], ang / np.maximum(np.diff(t), 1e-6)])


def align(sp_o, to, sp_i, ti):
    go = np.arange(0, to[-1], 0.1)
    gi = np.arange(0, ti[-1], 0.1)
    a = np.gradient(np.interp(go, to, sp_o))
    b = np.gradient(np.interp(gi, ti, sp_i))
    n = len(b); m = len(a)
    if m <= n + 5:
        return 0.0, 0.0
    best = (-9, 0)
    for lag in range(0, m - n, 2):
        c = np.corrcoef(a[lag:lag + n], b)[0, 1]
        if c > best[0]:
            best = (c, lag)
    return best[0], best[1] * 0.1


def windows4(arr, kw=4, n=50):
    """Four sub-windows at 50 % overlap, each Fourier-resampled to n samples."""
    L = arr.shape[1]
    w = L / (1 + (kw - 1) * .5)
    st = w * .5
    out = []
    for k in range(kw):
        seg = arr[:, int(round(k * st)):int(round(k * st + w))].astype('float32')
        if seg.shape[1] < 8:
            return []
        out.append(resample(seg, n, axis=1).astype('float32'))
    return out


PAT = re.compile(r'^([A-E])(\d{2})([A-Z]{3})([LR]?)(\d)_(\d)\.csv$')


def series_table(root):
    """Series list, one row per series, from the Lshin files (one per series)."""
    rows = []
    for f in glob.glob(os.path.join(root, 'inertial/lower/*/*/*.csv')):
        p = os.path.relpath(f, os.path.join(root, 'inertial/lower')).split(os.sep)
        age, sensor, name = p
        m = PAT.match(name)
        if not m:
            continue
        G, sub, ex, leg, perf, ser = m.groups()
        if sensor != 'Lshin' or ex not in ('SQT', 'KFE'):
            continue
        rows.append(dict(age=age, sensor=sensor, file=name, exercise=ex, leg=leg or 'NA',
                         perf=int(perf), series=int(ser), subject=G + sub, path=f))
    d = pd.DataFrame(rows).drop_duplicates(subset=['subject', 'exercise', 'leg', 'perf', 'series'])
    return d.sort_values(['exercise', 'subject', 'leg', 'perf', 'series']).reset_index(drop=True)


def build_one(r, root, out):
    leg = '' if (pd.isna(r.leg) or r.leg == 'NA') else r.leg
    name = '%s%s%s%d_%d' % (r.subject, r.exercise, leg, r.perf, r.series)
    f = os.path.join(out, name + '.npz')
    if os.path.exists(f):
        return None
    opt = opt_io.parse_optical(os.path.join(root, 'optical raw/rigid_bodies/lower/%s/%s.csv' % (r.subject[0], name)))
    to = opt['t']
    th, sh = ('thigh2', 'shin2') if leg == 'L' else ('thigh', 'shin')
    ang = knee(fill(opt[th]['q']), fill(opt[sh]['q']))
    pk = peaks(ang, 100.0)
    if len(pk) < 3:
        return 'few_peaks'
    b = (to[pk][:-1] + to[pk][1:]) / 2
    starts = np.r_[to[0], b]
    ends = np.r_[b, to[-1]]
    chans = []
    t = None
    for s in SENSORS:
        a = pd.read_csv(os.path.join(root, 'inertial/lower/%s/%s/%s.csv' % (r.subject[0], s, name)),
                        header=None, skiprows=1).values.astype('float64')
        chans.append(np.c_[a[:, 1:4], a[:, 4:7]].T.astype('float32'))  # 6 x T
        if t is None:
            t = a[:, 0] - a[0, 0]
    T = min(c.shape[1] for c in chans)
    chans = [c[:, :T] for c in chans]
    t = t[:T]
    X = np.concatenate(chans, 0)  # 24 x T
    sp_o = angspeed(fill(opt[sh]['q']), to)
    sp_i = np.linalg.norm(chans[0][:3], axis=0)
    corr, lag = align(sp_o, to, sp_i, t)
    wins = []
    for s0, e0 in zip(starts, ends):
        lo = s0 - lag
        hi = e0 - lag
        if hi <= lo or lo < 0 or hi > t[-1]:
            continue
        i0 = int(lo * 100)
        i1 = int(hi * 100)
        if i1 - i0 < 30:
            continue
        for w in windows4(X[:, i0:i1]):
            wins.append(w)
    if not wins:
        return 'no_windows'
    np.savez_compressed(f, X=np.stack(wins), label=np.int8(r.perf), exercise=r.exercise,
                        subject=r.subject, series=name, xcorr=corr, lag=lag)
    return 'ok'


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else '/downloads/phytmo'
    out = sys.argv[2] if len(sys.argv) > 2 else '/downloads/phytmo_port/cache'
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 90.0
    os.makedirs(out, exist_ok=True)
    d = series_table(root)
    t0 = time.time()
    n_new = 0
    fails = []
    for r in d.itertuples():
        if time.time() - t0 > budget:
            break
        try:
            st = build_one(r, root, out)
        except Exception as e:
            fails.append((r.subject, r.exercise, type(e).__name__, str(e)[:80]))
            continue
        if st == 'ok':
            n_new += 1
        elif st is not None:
            fails.append((r.subject, r.exercise, st, ''))
    total = len([x for x in os.listdir(out) if x.endswith('.npz')])
    print('built %d this call; cache has %d of %d series; failures %d'
          % (n_new, total, len(d), len(fails)))
    for f in fails[:10]:
        print('  fail', f)


if __name__ == '__main__':
    main()
