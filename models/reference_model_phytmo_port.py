# WHAT IT DOES: The source model, mode A (IMU only), reconstructed verbatim. MS(c, d=32) is the multi-scale convolutional block: three parallel branches with kernel sizes 3 / 7 / 15, each Conv-BN-GELU-Conv-GELU at width d, concatenated 
# FILE: models/reference_model_phytmo_port.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""The source model, mode A (IMU only), reconstructed verbatim.

MS(c, d=32) is the multi-scale convolutional block: three parallel branches with
kernel sizes 3 / 7 / 15, each Conv-BN-GELU-Conv-GELU at width d, concatenated and
projected by a 1x1 convolution to 2d.  Its output width is therefore always 64,
independent of the input channel count, so the mode A projection stays
Linear(64, 128) whatever MS is fed.

Heads are (exercise, correct-vs-wrong, third-for-parity, flat).  The third head
exists for architectural parity with the source model and is never trained here
because PHYTMO carries no error-type labels.
"""
import torch
import torch.nn as nn


class MS(nn.Module):
    def __init__(self, c, d=32):
        super().__init__()
        self.br = nn.ModuleList([
            nn.Sequential(nn.Conv1d(c, d, k, padding=k // 2), nn.BatchNorm1d(d), nn.GELU(),
                          nn.Conv1d(d, d, k, padding=k // 2), nn.GELU())
            for k in (3, 7, 15)])
        self.out = nn.Conv1d(3 * d, d * 2, 1)

    def forward(self, x):
        return self.out(torch.cat([b(x) for b in self.br], 1))


class Net(nn.Module):
    def __init__(self, c=24, use_emg=False):
        super().__init__()
        self.u = MS(c)
        self.use = use_emg
        self.e = MS(8)
        self.proj = nn.Linear(128 if use_emg else 64, 128)
        self.tr = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(128, 4, 256, dropout=.1, batch_first=True, norm_first=True), 2)
        self.att = nn.Linear(128, 1)
        self.h = nn.ModuleList([nn.Linear(128, n) for n in (2, 2, 2, 4)])

    def forward(self, a, b=None):
        u = self.u(a).transpose(1, 2)
        z = u
        z = self.tr(self.proj(z))
        w = torch.softmax(self.att(z).squeeze(-1), -1)
        z = (z * w[..., None]).sum(1)
        return [x(z) for x in self.h]
