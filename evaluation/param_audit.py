# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: evaluation/param_audit.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
import sys
import torch
import torch.nn as nn
sys.path.insert(0, '/downloads/phytmo_port')
from model import MS, Net


def count(m):
    return sum(p.numel() for p in m.parameters())


def breakdown(c, heads, use_emg):
    """Instantiate a Net with the given channel count and head sizes and break it down."""
    class V(nn.Module):
        def __init__(self):
            super().__init__()
            self.u = MS(c)
            self.e = MS(8)
            self.proj = nn.Linear(128 if use_emg else 64, 128)
            self.tr = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(128, 4, 256, dropout=.1, batch_first=True, norm_first=True), 2)
            self.att = nn.Linear(128, 1)
            self.h = nn.ModuleList([nn.Linear(128, n) for n in heads])
    v = V()
    parts = {}
    parts['IMU branch MS(%d)' % c] = count(v.u)
    parts['  branch k=3'] = count(v.u.br[0])
    parts['  branch k=7'] = count(v.u.br[1])
    parts['  branch k=15'] = count(v.u.br[2])
    parts['  out Conv1d(96,64,1)'] = count(v.u.out)
    parts['EMG branch MS(8) (instantiated, never called in mode A)'] = count(v.e)
    parts['projection Linear(%d,128)' % (128 if use_emg else 64)] = count(v.proj)
    parts['transformer encoder (2 layers)'] = count(v.tr)
    parts['attention pool Linear(128,1)'] = count(v.att)
    parts['heads %s' % (heads,)] = count(v.h)
    for i, hh in enumerate(v.h):
        parts['  head %d Linear(128,%d)' % (i, heads[i])] = count(hh)
    total = count(v)
    used = count(v.u) + count(v.proj) + count(v.tr) + count(v.att) + count(v.h)
    return parts, total, used


print('=== THE PORT AS IT RAN (24 channels, heads 2/2/2/4, IMU-only) ===')
p, total, used = breakdown(24, (2, 2, 2, 4), False)
for k, v in p.items():
    print('%-62s %8d' % (k, v))
print('%-62s %8d' % ('TOTAL instantiated', total))
print('%-62s %8d' % ('of which reachable in forward (EMG branch excluded)', used))
print()
print('=== SAME CLASS AT 48 CHANNELS (her IMU input), heads 2/2/2/4 ===')
p2, t2, u2 = breakdown(48, (2, 2, 2, 4), False)
for k in ['IMU branch MS(48)', 'EMG branch MS(8) (instantiated, never called in mode A)']:
    print('%-62s %8d' % (k, p2[k]))
print('%-62s %8d' % ('TOTAL', t2))
print()
print('=== 48 CHANNELS WITH HER HEADS (3,2,2,9) ===')
p3, t3, u3 = breakdown(48, (3, 2, 2, 9), False)
for k in ['IMU branch MS(48)', 'heads (3, 2, 2, 9)', '  head 0 Linear(128,3)', '  head 3 Linear(128,9)']:
    print('%-62s %8d' % (k, p3[k]))
print('%-62s %8d' % ('TOTAL', t3))
print()
print('=== ARITHMETIC OF THE GAP ===')
print('24 -> 48 channels, per extra channel: 32*3 + 32*7 + 32*15 = %d' % (32 * 3 + 32 * 7 + 32 * 15))
print('  24 extra channels x 800 = %d' % (24 * 800))
print('  head change (2,2,2,4) -> (3,2,2,9) = %d' % (p3['heads (3, 2, 2, 9)'] - p['heads (2, 2, 2, 4)']))
print('  364,683 + %d + %d = %d' % (24 * 800, p3['heads (3, 2, 2, 9)'] - p['heads (2, 2, 2, 4)'],
                                    364683 + 24 * 800 + p3['heads (3, 2, 2, 9)'] - p['heads (2, 2, 2, 4)']))
print('  quoted figure 384,657; gap to the reconstruction above: %d'
      % (384657 - (364683 + 24 * 800 + p3['heads (3, 2, 2, 9)'] - p['heads (2, 2, 2, 4)'])))
print()
print('=== WHAT THE PORT ACTUALLY FED THE MODEL ===')
print('X shape from the cache: 24 channels x 16 samples (50-sample sub-window, avg_pool1d k=3 s=3)')
