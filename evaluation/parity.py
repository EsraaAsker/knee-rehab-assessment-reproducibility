# WHAT IT DOES: Parity: her original in-memory path vs the streaming port, same reference batch.
# FILE: evaluation/parity.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# ENVIRONMENT: PORT_FOLD, PORT_RAW, PORT_SPLITS, PORT_WORK
# INVOKE: imported or run without arguments; see the module body
#
"""Parity: her original in-memory path vs the streaming port, same reference batch."""
import json, os, pathlib
import numpy as np, torch
from scipy.signal import resample
from torch.utils.data import DataLoader
from port2 import DS, Net, indices, PACK, WORK

# ---- copied verbatim from train_hierarchical_conditional_l3.py (her windowing) ----
def windows(arr, n, kw=4):
    L = arr.shape[1]; w = L / (1 + (kw - 1) * .5); st = w * .5
    return [resample(arr[:, int(round(k * st)):int(round(k * st + w))], n, axis=1).astype('float32') for k in range(kw)]
# ----------------------------------------------------------------------------------

import pathlib
WORK = pathlib.Path(os.environ.get('PORT_WORK', '/downloads/exp/port'))
RAW = pathlib.Path(os.environ.get('PORT_RAW', '/downloads/raw/dataset'))
SPLITS = pathlib.Path(os.environ.get('PORT_SPLITS', '/downloads'))
FOLD = int(os.environ.get('PORT_FOLD', '0'))
SPLIT = SPLITS / f'subject_independent_fold{FOLD}.json'

labels, tids, tr, va, te = indices('base')
stats = np.load(PACK / f'stats_f{FOLD}_base.npz')
mu_i, sd_i = stats['mu_i'].astype(np.float64), stats['sd_i'].astype(np.float64)
mu_e, sd_e = stats['mu_e'].astype(np.float64), stats['sd_e'].astype(np.float64)
RAW = str(RAW)

ref = tr[:16]                       # 16 fold-0 training trials, 64 windows
# ---- path A: her in-memory path ----
A = []
for t in ref:
    tid = str(tids[t])
    imu = np.load(f'{RAW}/{tid}/imu.npy'); emg = np.load(f'{RAW}/{tid}/emg.npy')
    wi = windows(imu, 593); we = windows(emg, 5037)
    for k in range(4):
        a = torch.from_numpy(wi[k]).double(); b = torch.from_numpy(we[k]).double()
        a = ((a - torch.from_numpy(mu_i)[:, None]) / torch.from_numpy(sd_i)[:, None]).float()
        b = ((b - torch.from_numpy(mu_e)[:, None]) / torch.from_numpy(sd_e)[:, None]).float()
        a = torch.nn.functional.avg_pool1d(a[None], 3, 3).squeeze(0)
        b = torch.nn.functional.avg_pool1d(b[None], 8, 8).squeeze(0)
        A.append((a, b))
# ---- path B: streaming port ----
ix = np.concatenate([np.arange(t * 4, t * 4 + 4) for t in ref])
B = [(a, b) for a, b, y in DataLoader(DS('base', ix, labels, stats), batch_size=1, shuffle=False)]
B = [(a[0], b[0]) for a, b in B]

da = max(float((x[0] - y[0]).abs().max()) for x, y in zip(A, B))
db = max(float((x[1] - y[1]).abs().max()) for x, y in zip(A, B))
print(f'reference batch: {len(A)} windows from {len(ref)} fold-0 training trials')
print(f'max |IMU diff| {da:.3e}   max |EMG diff| {db:.3e}   (input scale ~1 after normalisation)')

net = Net(128)
ck = WORK / f'best2_f{FOLD}_base.pt'
if ck.exists():
    st = torch.load(ck, map_location='cpu', weights_only=False)
    net.load_state_dict(st['model'])
    print('weights: fold', FOLD, 'checkpoint epoch', st['epoch'], 'inner_flat_macro_f1', round(st['inner_f1'], 4))
else:
    torch.manual_seed(1); st = {'epoch': 0}
    print('weights: no checkpoint on this machine, using a fresh seed-1 initialisation (parity is a data-path property)')
net.eval()
out = {}
with torch.no_grad():
    for nm, batch in (('A_her_path', A), ('B_port', B)):
        a = torch.stack([x[0] for x in batch]); b = torch.stack([x[1] for x in batch])
        qs = net(a, b)
        out[nm] = [q.numpy() for q in qs]
dl = max(float(np.abs(out['A_her_path'][j] - out['B_port'][j]).max()) for j in range(4))
agree = [bool((out['A_her_path'][j].argmax(1) == out['B_port'][j].argmax(1)).all()) for j in range(4)]
print(f'max |logit diff| across the four heads: {dl:.3e}')
print('argmax agreement per head (L1, L2, L3, flat9):', agree)
json.dump(dict(windows=len(A), trials=len(ref), max_imu_diff=da, max_emg_diff=db,
               max_logit_diff=dl, argmax_agree=agree, ckpt_epoch=int(st.get('epoch', 0)),
               stats_source='stats_base.npz, train-only per-channel moments'), open(WORK / f'parity_f{FOLD}.json', 'w'), indent=1)
