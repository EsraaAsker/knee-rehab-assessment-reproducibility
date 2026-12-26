# WHAT IT DOES: KneE-PAD -> shared derived representation -> per-repetition window cache. Shared space (identical to the GAITEX side, see gaitex_shared_cache.py): per sensor, 6 channels = gravity direction (3, unit vector, g units) + tu
# FILE: preprocessing/kneepad_shared_cache.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""KneE-PAD -> shared derived representation -> per-repetition window cache.

Shared space (identical to the GAITEX side, see gaitex_shared_cache.py):
  per sensor, 6 channels = gravity direction (3, unit vector, g units)
                          + turn rate (3, deg/s)
  The two sources measure different things; only quantities derivable in BOTH are kept:
    * turn rate: KneE-PAD MEASURES it (Delsys gyroscope, deg/s); GAITEX derives it from
      orientation. Same physical quantity, different provenance.
    * gravity direction: KneE-PAD derives it from the accelerometer by low-pass filtering
      (linear acceleration discarded); GAITEX derives it exactly from orientation.
  Nothing else survives the intersection: KneE-PAD's sEMG has no counterpart in GAITEX,
  and GAITEX's measured acceleration cannot be recovered for KneE-PAD once linear
  acceleration is removed.

Sensors used (4 of the 8 Delsys sensors; see SENSOR_PAIRS.md):
  sensor 1 right rectus femoris  -> slot thigh_R
  sensor 3 right tibialis anterior -> slot shin_R
  sensor 5 left rectus femoris   -> slot thigh_L
  sensor 7 left tibialis anterior -> slot shin_L
  Sensors 2,4,6,8 (hamstrings, gastrocnemius) are dropped: their GAITEX segment
  (thigh / shin) is already occupied by one sensor, and two sensors on one segment
  carry independent unknown mountings that cannot be merged in sensor frame.

Labels: binary only. Class IDs 0,3,6 (Squat, Extension, Gait) = correct;
1,2,4,5,7,8 = wrong. The original class id is kept alongside for per-exercise reporting.

Windowing (one rule for both sources): four sub-windows at 50 % overlap per repetition
(window = L/2.5, hop = L/5), each Fourier-resampled to 50 samples.
"""
import os, json, glob
import numpy as np

SRC = '/downloads/kp/kpdata/dataset'
OUT = '/downloads/release/cache_kneepad'
FS = 148.14814814814815
SENSORS = [(1, 'thigh_R'), (3, 'shin_R'), (5, 'thigh_L'), (7, 'shin_L')]
NSUB = 50
LOWPASS_S = 0.5
CLASS_EXERCISE = {0: 'Squat', 1: 'Squat', 2: 'Squat', 3: 'Extension', 4: 'Extension',
                  5: 'Extension', 6: 'Gait', 7: 'Gait', 8: 'Gait'}
CLASS_WRONG = {0: 0, 1: 1, 2: 1, 3: 0, 4: 1, 5: 1, 6: 0, 7: 1, 8: 1}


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


def gravity_dir(acc, fs, win_s=LOWPASS_S):
    """Low-pass the accelerometer and normalise: gravity direction in sensor frame."""
    k = max(3, int(round(win_s * fs)))
    kern = np.ones(k) / k
    out = np.empty_like(acc)
    for c in range(3):
        out[:, c] = np.convolve(acc[:, c], kern, mode='same')
    n = np.linalg.norm(out, axis=1, keepdims=True)
    n[n < 1e-9] = 1e-9
    return out / n


def windows(X, kw=4):
    L = X.shape[1]
    w = L / (1 + (kw - 1) * .5)
    st = w * .5
    out = []
    for k in range(kw):
        a = int(round(k * st)); b = int(round(k * st + w))
        piece = X[:, a:b].astype(np.float64)
        if piece.shape[1] < 8:
            return []
        out.append(fourier_resample(piece, NSUB).astype(np.float32))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SRC, '*', '*', '*', 'imu.npy')))
    prov = dict(source='KneE-PAD (Zenodo 10.5281/zenodo.12112951), dataset.zip, CC BY 4.0',
                stream='imu.npy (48 x N: 8 sensors, accelerometer XYZ then gyroscope XYZ)',
                derivation='turn rate = measured gyroscope (deg/s); gravity direction = '
                           'accelerometer low-passed over %.1f s and normalised to a unit vector'
                           % LOWPASS_S,
                fs=FS, n_sub=NSUB, sensors=[s for _, s in SENSORS], trials={})
    tot = 0
    for f in files:
        parts = f.split(os.sep)
        subj, cls, trial = parts[-4], int(parts[-3]), parts[-2]
        arr = np.load(f).astype(np.float64)          # [48, N]
        if arr.ndim != 2 or arr.shape[1] < 40:
            prov['trials']['%s/%d/%s' % (subj, cls, trial)] = dict(status='too_short', n=int(arr.shape[1]) if arr.ndim==2 else -1)
            continue
        chans = []
        for sid, slot in SENSORS:
            acc = arr[(sid - 1) * 6:(sid - 1) * 6 + 3, :].T   # [N,3]
            gyr = arr[(sid - 1) * 6 + 3:(sid - 1) * 6 + 6, :].T
            chans.append(np.concatenate([gravity_dir(acc, FS), gyr], axis=1))
        X = np.concatenate(chans, axis=1).T.astype(np.float32)   # [24, N]
        wins = windows(X)
        if not wins:
            prov['trials']['%s/%d/%s' % (subj, cls, trial)] = dict(status='short', n=arr.shape[1])
            continue
        np.savez_compressed(os.path.join(OUT, '%s_%d_%s.npz' % (subj, cls, trial)),
                            X=np.stack(wins).astype(np.float32),
                            wrong=np.array([CLASS_WRONG[cls]], dtype=np.int8),
                            cls=np.array([cls], dtype=np.int8),
                            exercise=CLASS_EXERCISE[cls], subject=subj, trial=trial,
                            sensors=np.array([s for _, s in SENSORS]))
        tot += 1
        prov['trials']['%s/%d/%s' % (subj, cls, trial)] = dict(status='ok', n=arr.shape[1], windows=4)
    prov['total_trials'] = tot
    prov['total_windows'] = tot * 4
    json.dump(prov, open(os.path.join(OUT, 'provenance.json'), 'w'), indent=1)
    print('trials', tot, 'windows', tot * 4)


if __name__ == '__main__':
    main()
