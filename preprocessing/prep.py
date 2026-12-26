# WHAT IT DOES: Build the per-subject window caches from the raw KneE-PAD arrays: four windows at 50 percent overlap, Fourier resample to 593 IMU and 5,037 EMG samples, plus the leave-one-trial-out z-scored copies, one npz per subject. Resumable; an existing file is skipped. This is her window construction, unchanged.
# READS: raw per-subject arrays under $PORT_RAW (the unpacked KneE-PAD dataset directory); the split files under $PORT_SPLITS
# WRITES: one npz per subject under $PORT_WORK
# INVOKE: PORT_RAW=/path/to/dataset PORT_SPLITS=configurations/folds PORT_WORK=/path/to/port python prep.py
#
"""Build the per-subject window caches from the raw KneE-PAD arrays.

One npz per subject in $PORT_WORK holding both the plain windows and the
leave-one-trial-out z-scored windows, so that every fold and every configuration
reads the same cached tensors. Resumable: an existing file is skipped.

Window construction is her code, unchanged: 4 windows at 50% overlap, Fourier
resample to 593 IMU / 5,037 EMG samples (scipy.signal.resample).
"""
import json
import os
import time
import pathlib

import numpy as np
from scipy.signal import resample

WORK = pathlib.Path(os.environ.get('PORT_WORK', '/downloads/exp/port'))
RAW = pathlib.Path(os.environ.get('PORT_RAW', '/downloads/raw/dataset'))
SPLITS = pathlib.Path(os.environ.get('PORT_SPLITS', '/downloads'))
N_FOLDS = int(os.environ.get('PORT_N_FOLDS', '5'))


def windows(arr, n, kw=4):
    """Verbatim from train_hierarchical_conditional_l3.py."""
    L = arr.shape[1]
    w = L / (1 + (kw - 1) * .5)
    st = w * .5
    return [resample(arr[:, int(round(k * st)):int(round(k * st + w))], n, axis=1).astype('float32') for k in range(kw)]


def loo_channel_z(arr, other_trials):
    """z-score each channel using the subject's OTHER trials only (leave-one-trial-out)."""
    if not other_trials:
        return arr.astype('float32')
    ref = np.concatenate(other_trials, axis=1).astype(np.float64)
    mu = ref.mean(1, keepdims=True)
    sd = ref.std(1, keepdims=True) + 1e-6
    return ((arr - mu) / sd).astype('float32')


def raw_label(tid):
    return int(tid.split('/')[1])


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    all_ids = set()
    for k in range(N_FOLDS):
        sp = SPLITS / f'subject_independent_fold{k}.json'
        if sp.exists():
            d = json.load(open(sp))
            all_ids |= set(d['train']) | set(d['inner_val']) | set(d['test'])
    by_subject = {}
    for t in sorted(all_ids):
        by_subject.setdefault(t.split('/')[0], []).append(t)
    t0 = time.time()
    for subj, ids in sorted(by_subject.items(), key=lambda kv: int(kv[0].split('_')[-1])):
        out = WORK / f'{subj}.npz'
        if out.exists():
            print(f'{subj}: cached, skipped', flush=True)
            continue
        raw_imu, raw_emg = {}, {}
        for tid in ids:
            ip = RAW / tid / 'imu.npy'
            ep = RAW / tid / 'emg.npy'
            if not ip.exists() or not ep.exists():
                continue
            a = np.load(ip)
            b = np.load(ep)
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != 48 or b.shape[0] != 8 or a.shape[1] < 2 or b.shape[1] < 2:
                print(f'  skipped {tid}: shapes {a.shape} {b.shape}', flush=True)
                continue
            raw_imu[tid] = a
            raw_emg[tid] = b
        good = [t for t in ids if t in raw_imu]
        imu = np.zeros((len(good), 4, 48, 593), np.float32)
        emg = np.zeros((len(good), 4, 8, 5037), np.float32)
        imu_loo = np.zeros_like(imu)
        emg_loo = np.zeros_like(emg)
        for i, tid in enumerate(good):
            imu[i] = np.stack(windows(raw_imu[tid], 593))
            emg[i] = np.stack(windows(raw_emg[tid], 5037))
            ai = loo_channel_z(raw_imu[tid], [raw_imu[o] for o in good if o != tid])
            bi = loo_channel_z(raw_emg[tid], [raw_emg[o] for o in good if o != tid])
            imu_loo[i] = np.stack(windows(ai, 593))
            emg_loo[i] = np.stack(windows(bi, 5037))
        np.savez_compressed(out, ids=np.array(good), imu=imu, emg=emg, imu_loo=imu_loo, emg_loo=emg_loo,
                            labels=np.array([raw_label(t) for t in good]))
        print(f'{subj}: {len(good)} trials cached ({time.time() - t0:.0f}s elapsed)', flush=True)
    print('prep done', flush=True)


if __name__ == '__main__':
    main()
