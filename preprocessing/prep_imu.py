# WHAT IT DOES: Build per-subject IMU window caches from the raw KneE-PAD arrays (IMU branch only). Window construction is her code verbatim (4 windows, 50% overlap, Fourier resample to 593). The trial list is the union of the five subj
# FILE: preprocessing/prep_imu.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""Build per-subject IMU window caches from the raw KneE-PAD arrays (IMU branch only).

Window construction is her code verbatim (4 windows, 50% overlap, Fourier resample to 593).
The trial list is the union of the five subject-independent split files, so the two
zero-length-EMG trials that the published pipeline drops are excluded by construction.
Resumable: an existing per-subject file is skipped.
"""
import json, pathlib, sys, time
import numpy as np
from scipy.signal import resample

RAW = pathlib.Path('/downloads/kneepad/raw/dataset')
SPLITS = pathlib.Path('/downloads/splits')
WORK = pathlib.Path('/downloads/exp/port')
WORK.mkdir(parents=True, exist_ok=True)

def windows(arr, n, kw=4):
    L = arr.shape[1]; w = L / (1 + (kw - 1) * .5); st = w * .5
    return [resample(arr[:, int(round(k * st)):int(round(k * st + w))], n, axis=1).astype('float32') for k in range(kw)]

def main():
    ids = set()
    for k in range(5):
        d = json.load(open(SPLITS / f'subject_independent_fold{k}.json'))
        ids |= set(d['train']) | set(d['inner_val']) | set(d['test'])
    by = {}
    for t in sorted(ids):
        by.setdefault(t.split('/')[0], []).append(t)
    t0 = time.time()
    for subj, tl in sorted(by.items(), key=lambda kv: int(kv[0].split('_')[-1])):
        out = WORK / f'{subj}.npz'
        if out.exists():
            print(f'{subj} cached', flush=True); continue
        good, arrs = [], []
        for tid in tl:
            p = RAW / tid / 'imu.npy'
            if not p.exists():
                print(f'  missing {tid}', flush=True); continue
            a = np.load(p)
            if a.ndim != 2 or a.shape[0] != 48 or a.shape[1] < 2:
                print(f'  skipped {tid} {a.shape}', flush=True); continue
            good.append(tid); arrs.append(np.stack(windows(a, 593)))
        np.savez(out, ids=np.array(good), imu=np.stack(arrs).astype(np.float32),
                 labels=np.array([int(t.split('/')[1]) for t in good]))
        print(f'{subj}: {len(good)} trials ({time.time()-t0:.0f}s)', flush=True)
    print('prep done', flush=True)

main()
