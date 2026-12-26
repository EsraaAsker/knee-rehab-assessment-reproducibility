# WHAT IT DOES: port4: the same architecture and training protocol as port3, with the epoch-selection rule fixed before any held-out number was seen. Changes from port3.py, and nothing else: * every epoch's checkpoint is kept (e{ep}_f{F
# FILE: experiments/experiment_20_corrected_port_reruns/port4.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# ENVIRONMENT: PORT4_PACK, PORT4_WORK, PORT_EMG_ENV, PORT_FOLD, PORT_NO_EMG, PORT_RAW, PORT_SEED, PORT_SPLITS, PORT_TW
# INVOKE: python port4.py CONFIG MINUTES WHICH
#
"""port4: the same architecture and training protocol as port3, with the epoch-selection rule
fixed before any held-out number was seen.

Changes from port3.py, and nothing else:
  * every epoch's checkpoint is kept (e{ep}_f{F}_{cfg}[_s{seed}].pt), so selection can pick any epoch;
  * each epoch logs inner-validation L2 balanced accuracy (the 2-class Correct/Wrong head, her rule:
    mean of the four window distributions, argmax) and inner-validation L3 balanced accuracy
    (E1/E2 head argmax on inner-validation trials whose true class is wrong), alongside the
    inner_flat_macro_f1 that port3 selected on;
  * the selected checkpoint is the argmax of inner-validation L2 BA, earliest epoch on ties.
Inner validation subjects are unchanged (the split file's inner_val list); held-out folds are never
read during training or selection.
"""
from __future__ import annotations

import argparse
import json
import time
import pathlib
import os

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

torch.set_num_threads(1)

WORK = pathlib.Path(os.environ.get('PORT4_WORK', '/downloads/exp/port4work'))
RAW = pathlib.Path(os.environ.get('PORT_RAW', '/downloads/raw/dataset'))
SPLITS = pathlib.Path(os.environ.get('PORT_SPLITS', '/downloads/exp/splits'))
# The packed memmaps and per-fold channel statistics are identical across rules, so port4 reuses
# the ones port3 already built rather than spending ~10 minutes per fold rebuilding them.
PACK = pathlib.Path(os.environ.get('PORT4_PACK', '/downloads/exp/port/pack'))
FOLD = int(os.environ.get('PORT_FOLD', '0'))
SEED = int(os.environ.get('PORT_SEED', '1'))
NO_EMG = os.environ.get('PORT_NO_EMG', '0') == '1'
TW = os.environ.get('PORT_TW', '0') == '1'   # time-warp augmentation on the training set only
SPLIT = SPLITS / f'subject_independent_fold{FOLD}.json'
WORK.mkdir(parents=True, exist_ok=True)


def ssuf():
    return '' if SEED == 1 else f'_s{SEED}'


def pack(which='base'):
    PACK.mkdir(parents=True, exist_ok=True)
    files = sorted(WORK.glob('Subject_*.npz'), key=lambda p: int(p.stem.split('_')[-1]))
    n = 0
    for f in files:
        d = np.load(f)
        n += len(d['ids'])
    ki = 'imu_loo' if which == 'loo' else 'imu'
    ke = 'emg_loo' if which == 'loo' else 'emg'
    imu = np.lib.format.open_memmap(PACK / f'imu_{which}.npy', mode='w+', dtype=np.float32, shape=(n, 4, 48, 593))
    emg = np.lib.format.open_memmap(PACK / f'emg_{which}.npy', mode='w+', dtype=np.float32, shape=(n, 4, 8, 5037))
    labels = np.empty(n, np.int64)
    tids = []
    i = 0
    t0 = time.time()
    for f in files:
        d = np.load(f)
        k = len(d['ids'])
        imu[i:i + k] = d[ki]
        emg[i:i + k] = d[ke]
        labels[i:i + k] = d['labels']
        tids += [str(t) for t in d['ids']]
        i += k
        print(f'packed {f.stem} {i}/{n} ({time.time() - t0:.0f}s)', flush=True)
    imu.flush()
    emg.flush()
    np.save(PACK / f'labels_{which}.npy', labels)
    np.save(PACK / f'tids_{which}.npy', np.array(tids, dtype=object), allow_pickle=True)
    print('pack done', n, flush=True)


def channel_stats(which, train_mask):
    imu = np.load(PACK / f'imu_{which}.npy', mmap_mode='r')
    emg = np.load(PACK / f'emg_{which}.npy', mmap_mode='r')
    si = np.zeros(48); si2 = np.zeros(48); ne = 0
    se = np.zeros(8); se2 = np.zeros(8); nee = 0
    for k in np.flatnonzero(train_mask):
        a = np.asarray(imu[k], np.float64)
        si += a.sum((0, 2)); si2 += (a ** 2).sum((0, 2)); ne += a.shape[0] * a.shape[2]
        b = np.asarray(emg[k], np.float64)
        se += b.sum((0, 2)); se2 += (b ** 2).sum((0, 2)); nee += b.shape[0] * b.shape[2]
    mu_i = si / ne; sd_i = np.sqrt(np.maximum(si2 / ne - mu_i ** 2, 0)) + 1e-6
    mu_e = se / nee; sd_e = np.sqrt(np.maximum(se2 / nee - mu_e ** 2, 0)) + 1e-6
    np.savez(PACK / f'stats_f{FOLD}_{which}.npz', mu_i=mu_i, sd_i=sd_i, mu_e=mu_e, sd_e=sd_e)
    print('stats', which, 'imu mu range', float(mu_i.min()), float(mu_i.max()), flush=True)


class MS(nn.Module):
    def __init__(self, c, d=32):
        super().__init__()
        self.br = nn.ModuleList([nn.Sequential(nn.Conv1d(c, d, k, padding=k // 2), nn.BatchNorm1d(d), nn.GELU(),
                                              nn.Conv1d(d, d, k, padding=k // 2), nn.GELU()) for k in (3, 7, 15)])
        self.out = nn.Conv1d(3 * d, d * 2, 1)

    def forward(self, x):
        return self.out(torch.cat([b(x) for b in self.br], 1))


class Net(nn.Module):
    def __init__(self, width=128, use_emg=None):
        super().__init__()
        if use_emg is None:
            use_emg = not NO_EMG
        self.use = use_emg
        self.u = MS(48); self.e = MS(8)
        self.proj = nn.Linear(128 if use_emg else 64, 128)
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(128, 4, 256, dropout=.1, batch_first=True, norm_first=True), 2)
        self.att = nn.Linear(128, 1)
        self.bott = nn.Linear(128, width) if width != 128 else nn.Identity()
        self.h = nn.ModuleList([nn.Linear(width, n) for n in (3, 2, 2, 9)])

    def forward(self, a, b, want_embed=False):
        u = self.u(a).transpose(1, 2)
        if self.use:
            e = torch.abs(b); e = self.e(e)
            e = nn.functional.adaptive_avg_pool1d(e, u.shape[1]).transpose(1, 2)
            z = torch.cat([u, e], -1)
        else:
            z = u
        z = self.tr(self.proj(z))
        w = torch.softmax(self.att(z).squeeze(-1), -1)
        z = (w[..., None] * z).sum(1)
        zz = self.bott(z)
        out = [x(zz) for x in self.h]
        return (out, zz) if want_embed else out


class DS(Dataset):
    """Yields one window at a time from the memmap, already normalised and pooled."""

    def __init__(self, which, ix, labels, stats, augment=False):
        self.imu = np.load(PACK / f'imu_{which}.npy', mmap_mode='r')
        self.emg = np.load(PACK / f'emg_{which}.npy', mmap_mode='r')
        self.ix = ix; self.y = labels; self.aug = augment
        self.mu_i, self.sd_i = stats['mu_i'].astype(np.float32), stats['sd_i'].astype(np.float32)
        self.mu_e, self.sd_e = stats['mu_e'].astype(np.float32), stats['sd_e'].astype(np.float32)

    def __len__(self):
        return len(self.ix)

    def __getitem__(self, j):
        w = self.ix[j]
        k, kk = int(w) // 4, int(w) % 4
        a = (np.asarray(self.imu[k][kk]) - self.mu_i[:, None]) / self.sd_i[:, None]
        b = (np.asarray(self.emg[k][kk]) - self.mu_e[:, None]) / self.sd_e[:, None]
        a = torch.from_numpy(a.astype(np.float32)); b = torch.from_numpy(b.astype(np.float32))
        if os.environ.get('PORT_EMG_ENV', '0') == '1':
            b = b.abs()  # experiment: rectify BEFORE smoothing
        a = nn.functional.avg_pool1d(a[None], 3, 3).squeeze(0); b = nn.functional.avg_pool1d(b[None], 8, 8).squeeze(0)
        if self.aug:
            a = a + torch.randn_like(a) * .02; b = b + torch.randn_like(b) * .02
            if TW:
                # time-warping: resample the window by a random factor, then back to its length,
                # the same factor for the IMU and EMG blocks so they stay aligned in time
                fac = float(np.random.uniform(0.8, 1.2))
                La = a.shape[-1]; nLa = max(8, int(round(La * fac)))
                a = nn.functional.interpolate(a[None], size=nLa, mode='linear', align_corners=False)
                a = nn.functional.interpolate(a, size=La, mode='linear', align_corners=False).squeeze(0)
                Lb = b.shape[-1]; nLb = max(8, int(round(Lb * fac)))
                b = nn.functional.interpolate(b[None], size=nLb, mode='linear', align_corners=False)
                b = nn.functional.interpolate(b, size=Lb, mode='linear', align_corners=False).squeeze(0)
        return a, b, int(self.y[k])


def win(trial_ix):
    trial_ix = np.asarray(trial_ix)
    return np.repeat(trial_ix * 4, 4) + np.tile(np.arange(4), len(trial_ix))


def indices(which):
    labels = np.load(PACK / f'labels_{which}.npy')
    tids = np.load(PACK / f'tids_{which}.npy', allow_pickle=True)
    tids = np.array([str(t) for t in tids])
    idx = {t: i for i, t in enumerate(tids)}
    split = json.load(open(SPLIT))
    tr = np.array([idx[t] for t in split['train'] if t in idx])
    va = np.array([idx[t] for t in split['inner_val'] if t in idx])
    te = np.array([idx[t] for t in split['test'] if t in idx])
    return labels, tids, tr, va, te


def inner_scores(pv, va_labels):
    """Inner-validation balanced accuracies from the per-window softmaxes pv[0..3].
    L2: her 2-class Correct/Wrong head, four window distributions averaged per trial, argmax.
    L3: E1/E2 head argmax on the trials whose true class is wrong."""
    trial = pv[1].reshape(len(va_labels), 4, -1).mean(1)
    wrong = (va_labels % 3) != 0
    l2 = float(balanced_accuracy_score(wrong, trial[:, 1] >= 0.5))
    l3 = None
    if wrong.sum() and len(set((va_labels % 3)[wrong])) > 1:
        e = pv[2].reshape(len(va_labels), 4, -1).mean(1)
        l3 = float(balanced_accuracy_score((va_labels % 3)[wrong] - 1, e[wrong].argmax(1)))
    return l2, l3


def train(args):
    cfg = args.config
    which = 'loo' if cfg == 'loo' else 'base'
    labels, tids, tr, va, te = indices(which)
    stats = np.load(PACK / f'stats_f{FOLD}_{which}.npz') if (PACK / f'stats_f{FOLD}_{which}.npz').exists() else None
    if stats is None:
        m = np.zeros(len(labels), bool); m[tr] = True
        channel_stats(which, m); stats = np.load(PACK / f'stats_f{FOLD}_{which}.npz')
    print(f'config {args.config}: windows train {len(tr)} inner {len(va)} test {len(te)}', flush=True)
    width = 16 if args.config == 'w16' else 64 if args.config == 'w64' else 256 if args.config == 'w256' else 128
    torch.manual_seed(SEED); np.random.seed(SEED)
    net = Net(width, use_emg=(args.config != 'modea'))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 25)
    ck = WORK / f'ck4_f{FOLD}_{args.config}{ssuf()}.pt'
    log = WORK / f'log4_f{FOLD}_{cfg}{ssuf()}.json'
    hist = json.load(open(log)) if log.exists() else []
    start, start_batch, perm_saved = 0, 0, None
    if ck.exists():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        net.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sch.load_state_dict(st['sch'])
        start = int(st['epoch']); start_batch = int(st.get('batch', 0)); perm_saved = st.get('perm')
        if st.get('np_rng') is not None:  # FIX: restore NumPy RNG too
            np.random.set_state(st['np_rng'])
        if st.get('rng') is not None:
            torch.set_rng_state(st['rng'])
        print(f'resuming at epoch {start} batch {start_batch}', flush=True)
    w = []
    for c in range(4):
        n = (3, 2, 2, 9)[c]
        base = ((labels[tr] % 3)[labels[tr] % 3 != 0] - 1) if c == 2 else (labels[tr] if c == 3 else labels[tr] // 3 if c == 0 else (labels[tr] % 3 != 0).astype(int))
        cnt = np.bincount(base, minlength=n)
        w.append(torch.tensor(cnt.sum() / (n * np.maximum(cnt, 1)), dtype=torch.float32))
    trw = win(tr)
    ds_tr = DS(which, trw, labels, stats, True)
    dl_va = DataLoader(DS(which, win(va), labels, stats), batch_size=64)
    n_b = (len(trw) + 31) // 32
    t_end = time.time() + args.minutes * 60
    prev = [h['inner_flat_macro_f1'] for h in hist]
    for ep in range(start, 25):
        if time.time() > t_end:
            print(f'time budget reached at epoch {ep}', flush=True); break
        perm = perm_saved if (ep == start and perm_saved is not None) else torch.randperm(len(trw)).tolist()
        net.train(); t0 = time.time()
        b0 = start_batch if ep == start else 0
        stopped = False
        for bi in range(b0, n_b):
            idx = perm[bi * 32:(bi + 1) * 32]
            items = [ds_tr[i] for i in idx]
            a = torch.stack([x[0] for x in items]); b = torch.stack([x[1] for x in items])
            y = torch.tensor([x[2] for x in items], dtype=torch.long)
            qs = net(a, b)
            tg = [y // 3, (y % 3 != 0).long(), (y % 3 - 1).clamp_min(0).long(), y]
            loss = (nn.functional.cross_entropy(qs[0], tg[0], weight=w[0], label_smoothing=.05)
                    + nn.functional.cross_entropy(qs[1], tg[1], weight=w[1], label_smoothing=.05)
                    + nn.functional.cross_entropy(qs[3], tg[3], weight=w[3], label_smoothing=.05))
            wr = (y % 3) != 0
            if wr.any():
                loss = loss + nn.functional.cross_entropy(qs[2][wr], tg[2][wr], weight=w[2], label_smoothing=.05)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2); opt.step()
            if (bi + 1) % 25 == 0 and bi + 1 < n_b:
                torch.save({'np_rng': np.random.get_state(), 'rng': torch.get_rng_state(),
                        'model': net.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict(),
                            'epoch': ep, 'batch': bi + 1, 'perm': perm,
                            'inner_f1': prev[-1] if prev else float('nan')}, ck)
                if time.time() > t_end:
                    print(f'mid-epoch stop at epoch {ep} batch {bi + 1}/{n_b}', flush=True)
                    stopped = True; break
        if stopped:
            break
        sch.step()
        net.eval(); pv = [[] for _ in range(4)]
        with torch.no_grad():
            for a, b, y in dl_va:
                for j, q in enumerate(net(a, b)):
                    pv[j].append(torch.softmax(q, 1).numpy())
        pv = [np.concatenate(x) for x in pv]
        score = f1_score(np.repeat(labels[va], 4), pv[3].argmax(1), average='macro')
        l2_ba, l3_ba = inner_scores(pv, labels[va])
        rec = dict(epoch=ep + 1, inner_flat_macro_f1=float(score),
                   inner_l2_ba=l2_ba, inner_l3_ba=l3_ba, seconds=round(time.time() - t0, 1))
        hist.append(rec); json.dump(hist, open(log, 'w'), indent=1)
        torch.save({'np_rng': np.random.get_state(), 'rng': torch.get_rng_state(),
                        'model': net.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict(),
                    'epoch': ep + 1, 'batch': 0, 'inner_f1': float(score),
                    'inner_l2_ba': l2_ba, 'inner_l3_ba': l3_ba}, ck)
        # every epoch is kept, so the selection rule can choose any of them
        torch.save({'model': net.state_dict(), 'epoch': ep + 1, 'inner_f1': float(score),
                    'inner_l2_ba': l2_ba, 'inner_l3_ba': l3_ba},
                   WORK / f'e{ep + 1:02d}_f{FOLD}_{args.config}{ssuf()}.pt')
        if not prev or score >= max(prev):
            torch.save({'model': net.state_dict(), 'epoch': ep + 1, 'inner_f1': float(score)},
                       WORK / f'oldrule2_f{FOLD}_{args.config}{ssuf()}.pt')
        prev.append(score)
        print(f'epoch {ep + 1} inner_flat_macro_f1 {score:.4f} inner_l2_ba {l2_ba:.4f} '
              f'inner_l3_ba {("nan" if l3_ba is None else f"{l3_ba:.4f}")} ({rec["seconds"]}s)', flush=True)
    print('train step finished', flush=True)


def select(cfg):
    """The pre-registered rule: argmax inner-validation L2 BA, earliest epoch on ties."""
    log = WORK / f'log4_f{FOLD}_{cfg}{ssuf()}.json'
    hist = json.load(open(log))
    if len(hist) < 25:
        print(f'only {len(hist)} epochs logged, not selecting yet', flush=True)
        return 1
    best = None
    for h in hist:  # hist is in epoch order, so the first maximum is the earliest epoch
        if h.get('inner_l2_ba') is None:
            continue
        if best is None or h['inner_l2_ba'] > best['inner_l2_ba']:
            best = h
    src = WORK / f'e{best["epoch"]:02d}_f{FOLD}_{cfg}{ssuf()}.pt'
    st = torch.load(src, map_location='cpu', weights_only=False)
    torch.save({'model': st['model'], 'epoch': int(st['epoch']),
                'inner_f1': float(st['inner_f1']),
                'inner_l2_ba': float(st['inner_l2_ba']),
                'inner_l3_ba': st['inner_l3_ba'],
                'selection': 'argmax inner-val L2 BA, earliest epoch on ties'},
               WORK / f'best4_f{FOLD}_{cfg}{ssuf()}.pt')
    print(f'selected epoch {best["epoch"]} inner_l2_ba {best["inner_l2_ba"]:.4f} '
          f'(inner_l3_ba {best["inner_l3_ba"]}, inner_flat_macro_f1 {best["inner_flat_macro_f1"]:.4f})', flush=True)
    print('selection written', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['pack', 'train', 'stats', 'select'])
    ap.add_argument('--config', default='base', choices=['base', 'loo', 'w16', 'w64', 'modea', 'tw', 'w256'])
    ap.add_argument('--which', default='base')
    ap.add_argument('--minutes', type=float, default=8.0)
    a = ap.parse_args()
    if a.mode == 'pack':
        pack(a.which)
    elif a.mode == 'stats':
        labels, tids, tr, va, te = indices(a.which)
        m = np.zeros(len(labels), bool); m[tr] = True
        channel_stats(a.which, m)
    elif a.mode == 'select':
        select(a.config)
    else:
        train(a)
