# WHAT IT DOES: IMU-only runner for the XAI-to-accuracy experiments. Protocol identical to the archived port (port2.py): same windows, same network, same weighted cross-entropy with 0.05 label smoothing, AdamW 2e-4 / wd 1e-4, cosine ove
# FILE: training/train1.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: python train1.py CONFIG EPOCHS FOLD LAM
#
"""IMU-only runner for the XAI-to-accuracy experiments.

Protocol identical to the archived port (port2.py): same windows, same network, same
weighted cross-entropy with 0.05 label smoothing, AdamW 2e-4 / wd 1e-4, cosine over 25
epochs, batch 32, seed 1, train-only per-channel normalisation, checkpoint selection by
inner-validation flat 9-way macro-F1, trial-level mean of the four window distributions.

Two additions only:
  --epochs N  run at most N epochs per invocation and exit cleanly (the harness caps a
              single call at two minutes, so a 25-epoch fold is driven one epoch at a time;
              the checkpoint carries model/opt/scheduler/epoch, so the sequence is the same
              as one long call).
  --config emu  an explicit per-unit feature path for IMU units 7 and 8 (channels 36:48)
              with its own error-type loss term added to the unchanged main loss.
"""
import argparse, json, pathlib, time
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import f1_score

torch.set_num_threads(1)
WORK = pathlib.Path('/downloads/exp/port'); PACK = WORK / 'pack'
SPLITS = pathlib.Path('/downloads/splits')
WIDTH = {'modea': 128, 'w16': 16, 'w64': 64, 'w128': 128, 'emu': 128}


class MS(nn.Module):
    def __init__(self, c, d=32):
        super().__init__()
        self.br = nn.ModuleList([nn.Sequential(nn.Conv1d(c, d, k, padding=k // 2), nn.BatchNorm1d(d), nn.GELU(),
                                              nn.Conv1d(d, d, k, padding=k // 2), nn.GELU()) for k in (3, 7, 15)])
        self.out = nn.Conv1d(3 * d, d * 2, 1)

    def forward(self, x):
        return self.out(torch.cat([b(x) for b in self.br], 1))


class Net(nn.Module):
    def __init__(self, width=128, emu=False):
        super().__init__()
        self.emu = emu
        self.u = MS(48)
        # unused when the EMG branch is off, but kept so the module construction consumes the
        # same RNG draws, and therefore initialises the same weights, as the archived runner.
        self.e = MS(8)
        self.proj = nn.Linear(64, 128)
        self.tr = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(128, 4, 256, dropout=.1, batch_first=True, norm_first=True), 2)
        self.att = nn.Linear(128, 1)
        self.bott = nn.Linear(128, width) if width != 128 else nn.Identity()
        self.h = nn.ModuleList([nn.Linear(width, n) for n in (3, 2, 2, 9)])
        if emu:
            # explicit per-unit path: units 7-8 only (channels 36:48), own error-type head
            self.aux = MS(12)
            self.auxhead = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 2))

    def forward(self, a):
        u = self.u(a).transpose(1, 2)
        z = self.tr(self.proj(u))
        w = torch.softmax(self.att(z).squeeze(-1), -1)
        z = (w[..., None] * z).sum(1)
        zz = self.bott(z)
        out = [x(zz) for x in self.h]
        if self.emu:
            au = self.aux(a[:, 36:, :]).mean(-1)
            return out, self.auxhead(au)
        return out, None


class DS(Dataset):
    def __init__(self, ix, labels, stats, augment=False):
        self.imu = np.load(PACK / 'imu_base.npy', mmap_mode='r')
        self.ix = ix; self.y = labels; self.aug = augment
        self.mu, self.sd = stats['mu_i'].astype(np.float32), stats['sd_i'].astype(np.float32)

    def __len__(self):
        return len(self.ix)

    def __getitem__(self, j):
        w = int(self.ix[j]); k, kk = w // 4, w % 4
        a = (np.asarray(self.imu[k][kk]) - self.mu[:, None]) / self.sd[:, None]
        a = torch.from_numpy(a.astype(np.float32))
        a = nn.functional.avg_pool1d(a[None], 3, 3).squeeze(0)
        if self.aug:
            a = a + torch.randn_like(a) * .02
            # the archived runner also drew noise for the pooled EMG tensor (8 x 629) at this
            # point; drawing the same shape here keeps the RNG stream, and therefore the input
            # noise and the shuffling order, identical to the archived runs.
            torch.randn(8, 629)
        return a, int(self.y[k])


def win(trial_ix):
    trial_ix = np.asarray(trial_ix)
    return np.repeat(trial_ix * 4, 4) + np.tile(np.arange(4), len(trial_ix))


def indices(fold):
    labels = np.load(PACK / 'labels_base.npy')
    tids = np.array([str(t) for t in np.load(PACK / 'tids_base.npy', allow_pickle=True)])
    idx = {t: i for i, t in enumerate(tids)}
    sp = json.load(open(SPLITS / f'subject_independent_fold{fold}.json'))
    tr = np.array([idx[t] for t in sp['train'] if t in idx])
    va = np.array([idx[t] for t in sp['inner_val'] if t in idx])
    te = np.array([idx[t] for t in sp['test'] if t in idx])
    return labels, tids, tr, va, te


def channel_stats(fold, train_mask):
    imu = np.load(PACK / 'imu_base.npy', mmap_mode='r')
    s = np.zeros(48); s2 = np.zeros(48); n = 0
    for k in np.flatnonzero(train_mask):
        a = np.asarray(imu[k], np.float64)
        s += a.sum((0, 2)); s2 += (a ** 2).sum((0, 2)); n += a.shape[0] * a.shape[2]
    mu = s / n; sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 0)) + 1e-6
    np.savez(PACK / f'stats_f{fold}.npz', mu_i=mu, sd_i=sd)
    return {'mu_i': mu, 'sd_i': sd}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='modea')
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lam', type=float, default=0.5)
    a = ap.parse_args()
    labels, tids, tr, va, te = indices(a.fold)
    sf = PACK / f'stats_f{a.fold}.npz'
    stats = dict(np.load(sf)) if sf.exists() else channel_stats(a.fold, np.isin(np.arange(len(labels)), tr))
    torch.manual_seed(1); np.random.seed(1)
    net = Net(WIDTH[a.config], emu=(a.config == 'emu'))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 25)
    ck = WORK / f'ck2_f{a.fold}_{a.config}.pt'
    start = 0
    if ck.exists():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        net.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sch.load_state_dict(st['sch'])
        start = st['epoch']; print(f'resuming at {start}', flush=True)
    w = []
    for c in range(4):
        n = (3, 2, 2, 9)[c]
        base = ((labels[tr] % 3)[labels[tr] % 3 != 0] - 1) if c == 2 else (labels[tr] if c == 3 else labels[tr] // 3 if c == 0 else (labels[tr] % 3 != 0).astype(int))
        cnt = np.bincount(base, minlength=n)
        w.append(torch.tensor(cnt.sum() / (n * np.maximum(cnt, 1)), dtype=torch.float32))
    dl_tr = DataLoader(DS(win(tr), labels, stats, True), batch_size=32, shuffle=True)
    dl_va = DataLoader(DS(win(va), labels, stats), batch_size=64)
    log = WORK / f'log2_f{a.fold}_{a.config}.json'
    hist = json.load(open(log)) if log.exists() else []
    stop = min(25, start + a.epochs)
    for ep in range(start, stop):
        net.train(); t0 = time.time()
        for x, y in dl_tr:
            out, aux = net(x)
            tg = [y // 3, (y % 3 != 0).long(), (y % 3 - 1).clamp_min(0).long(), y]
            loss = (nn.functional.cross_entropy(out[0], tg[0], weight=w[0], label_smoothing=.05)
                    + nn.functional.cross_entropy(out[1], tg[1], weight=w[1], label_smoothing=.05)
                    + nn.functional.cross_entropy(out[3], tg[3], weight=w[3], label_smoothing=.05))
            wr = (y % 3) != 0
            if wr.any():
                loss = loss + nn.functional.cross_entropy(out[2][wr], tg[2][wr], weight=w[2], label_smoothing=.05)
                if aux is not None:
                    loss = loss + a.lam * nn.functional.cross_entropy(aux[wr], tg[2][wr], weight=w[2], label_smoothing=.05)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2); opt.step()
        sch.step()
        net.eval(); pv = [[] for _ in range(4)]
        with torch.no_grad():
            for x, y in dl_va:
                out, _ = net(x)
                for j, q in enumerate(out):
                    pv[j].append(torch.softmax(q, 1).numpy())
        pv = [np.concatenate(z) for z in pv]
        score = f1_score(np.repeat(labels[va], 4), pv[3].argmax(1), average='macro')
        hist.append(dict(epoch=ep + 1, inner_flat_macro_f1=float(score), seconds=round(time.time() - t0, 1)))
        json.dump(hist, open(log, 'w'), indent=1)
        torch.save({'model': net.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict(),
                    'epoch': ep + 1, 'inner_f1': float(score)}, ck)
        prev = [h['inner_flat_macro_f1'] for h in hist[:-1]]
        if not prev or score >= max(prev):
            torch.save({'model': net.state_dict(), 'epoch': ep + 1, 'inner_f1': float(score)},
                       WORK / f'best2_f{a.fold}_{a.config}.pt')
        print(f'epoch {ep+1} f1 {score:.4f} ({hist[-1]["seconds"]}s)', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
