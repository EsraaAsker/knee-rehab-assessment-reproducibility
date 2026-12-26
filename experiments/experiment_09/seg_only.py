# WHAT IT DOES: Repetition-detection agreement with a refractory period matched to the repetition rate.
# FILE: experiments/experiment_09/seg_only.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python seg_only.py
#
"""Repetition-detection agreement with a refractory period matched to the repetition rate."""
import numpy as np, pandas as pd, sys
sys.path.insert(0, '/tmp')
import phy_lib as L
from scipy.signal import find_peaks

def gyro_events(gyr, t, period, fs=100.0, fc=3.0, frac=0.2):
    k = max(1, int(fs / fc))
    g = np.convolve(np.linalg.norm(gyr, axis=1), np.ones(k) / k, mode='same')
    k2 = max(1, int(fs * 0.4))
    a = g - np.convolve(g, np.ones(k2) / k2, mode='same')
    prom = frac * (np.percentile(a, 90) - np.percentile(a, 10))
    p, _ = find_peaks(a, distance=max(1, int(0.8 * period * fs)), prominence=prom)
    return t[p]

seg = pd.read_csv('/tmp/out5/seg.csv')
rows = []
for r in seg.itertuples():
    if np.isnan(r.lag):
        continue
    s = r.name
    o = L.parse_optical(f"/tmp/phy/optical raw/rigid_bodies/lower/{s[0]}/{s}.csv")
    tb, sb = L.opt_bodies(r.leg if r.leg in ('L', 'R') else 'R')
    po = o['t'][L.rep_peaks(L.knee_angle(o[tb], o[sb]), 100.0)]
    if len(po) < 3:
        continue
    period = float(np.median(np.diff(po)))
    t, gyr, acc, mag = L.load_imu(s, 'Lshin' if r.leg != 'R' else 'Rshin')
    pg = gyro_events(gyr, t, period) + r.lag
    lo = r.dur_opt * 0 + (o['t'][0] + 0.5)
    hi = o['t'][-1] - 0.5
    # overlap in optical time: the aligned IMU window
    lo = max(lo, 0.5 + r.lag)
    hi = min(hi, r.dur_imu + r.lag - 0.5)
    bounds = np.r_[lo, po[(po > lo) & (po < hi)], hi]
    reps = len(bounds) - 1
    ge = pg[(pg > lo) & (pg < hi)]
    counts = np.histogram(ge, bins=bounds)[0]
    rows.append(dict(name=s, exercise=r.exercise, leg=r.leg, period=period, reps=reps,
                     gyro=len(ge), one=int((counts == 1).sum()), zero=int((counts == 0).sum()),
                     many=int((counts > 1).sum())))
d = pd.DataFrame(rows)
d.to_csv('/tmp/out5/seg2.csv', index=False)
print('series', len(d))
for ex, g in d.groupby('exercise'):
    print('%s: %d series, %d optical repetitions, one %d (%.1f%%), none %d (%.1f%%), >1 %d (%.1f%%); detections %d'
          % (ex, len(g), g.reps.sum(), g.one.sum(), 100*g.one.sum()/g.reps.sum(), g.zero.sum(),
             100*g.zero.sum()/g.reps.sum(), g.many.sum(), 100*g.many.sum()/g.reps.sum(), g.gyro.sum()))
print('all: %d repetitions, %d with exactly one detection (%.1f%%), %d none (%.1f%%), %d more than one (%.1f%%)'
      % (d.reps.sum(), d.one.sum(), 100*d.one.sum()/d.reps.sum(), d.zero.sum(),
         100*d.zero.sum()/d.reps.sum(), d.many.sum(), 100*d.many.sum()/d.reps.sum()))
print('median repetition period: %.2f s (SQT %.2f, KFE %.2f)' % (d.period.median(),
      d[d.exercise=='SQT'].period.median(), d[d.exercise=='KFE'].period.median()))
