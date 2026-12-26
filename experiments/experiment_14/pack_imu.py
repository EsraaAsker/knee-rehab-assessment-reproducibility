# WHAT IT DOES: Consolidate the per-subject IMU caches into one float32 memmap (+ labels, + trial ids).
# FILE: experiments/experiment_14/pack_imu.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python pack_imu.py
#
"""Consolidate the per-subject IMU caches into one float32 memmap (+ labels, + trial ids)."""
import pathlib
import numpy as np
WORK = pathlib.Path('/downloads/exp/port'); PACK = WORK/'pack'; PACK.mkdir(parents=True, exist_ok=True)
files = sorted(WORK.glob('Subject_*.npz'), key=lambda p: int(p.stem.split('_')[-1]))
n = sum(len(np.load(f)['ids']) for f in files)
imu = np.lib.format.open_memmap(PACK/'imu_base.npy', mode='w+', dtype=np.float32, shape=(n, 4, 48, 593))
labels = np.empty(n, np.int64); tids = []
i = 0
for f in files:
    d = np.load(f); k = len(d['ids'])
    imu[i:i+k] = d['imu']; labels[i:i+k] = d['labels']; tids += [str(t) for t in d['ids']]; i += k
imu.flush()
np.save(PACK/'labels_base.npy', labels)
np.save(PACK/'tids_base.npy', np.array(tids, dtype=object), allow_pickle=True)
print('pack done', n, flush=True)
