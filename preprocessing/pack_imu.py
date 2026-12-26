# WHAT IT DOES: Consolidate the per-subject IMU caches into one float32 memmap (+ labels, + trial ids).
# FILE: preprocessing/pack_imu.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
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
