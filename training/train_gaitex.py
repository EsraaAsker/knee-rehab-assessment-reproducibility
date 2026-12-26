# WHAT IT DOES: GAITEX neural arm: her architecture and decision layers on derived pseudo-inertial channels. Same arm structure as the KneE-PAD / PHYTMO port: * MS(c, d=32) multi-scale conv block (kernels 3/7/15), 2 TransformerEncoderLa
# FILE: training/train_gaitex.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: python train_gaitex.py BUDGET EPOCHS FOLDS
#
#!/usr/bin/env python3
"""GAITEX neural arm: her architecture and decision layers on derived pseudo-inertial channels.

Same arm structure as the KneE-PAD / PHYTMO port:
  * MS(c, d=32) multi-scale conv block (kernels 3/7/15), 2 TransformerEncoderLayers d=128
    nhead=4 ff=256 dropout .1 norm_first, attention pooling, four heads
  * heads (n_exercise, 2, n_error_type, n_flat) = (2, 2, 3, 8) on GAITEX
  * loss = CE(exercise) + CE(correct-vs-wrong) + CE(flat) + CE(error type on wrong windows only),
    label smoothing 0.05, class-weighted as in the port
  * AdamW lr 2e-4 wd 1e-4, cosine over 25 epochs, batch 32, grad clip 2, input noise sigma 0.02
  * input: avg_pool1d(3,3) on the 50-sample sub-windows -> 16 samples, train-fold channel stats
  * folds: leave-one-subject-out (19), the GAITEX protocol; no inner validation, final epoch scored

Decision layers, identical names to the KneE-PAD evaluation:
  L2 (her rule)  = argmax of the 2-class correct/wrong head
  L2_flat        = flat 8-way head collapsed to p_correct, threshold 0.5
  L3             = error-type head argmax on truly-wrong windows (3-way here, binary on KneE-PAD)
  L1             = exercise accuracy
  probe          = PCA(50) + logistic regression on the 128-d pooled embedding, 5-fold CV,
                   subject identity; embeddings are taken from the fold model that did NOT
                   train on that window's subject, so the probe is leakage-free
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(1)
CACHE = '/downloads/gaitex_neural/cache'
OUT = '/downloads/gaitex_neural/results'
EPOCHS = 25
BATCH = 32


class MS(nn.Module):
    def __init__(self, c, d=32):
        super().__init__()
        self.br = nn.ModuleList([nn.Sequential(nn.Conv1d(c, d, k, padding=k // 2), nn.BatchNorm1d(d), nn.GELU(),
                                               nn.Conv1d(d, d, k, padding=k // 2), nn.GELU()) for k in (3, 7, 15)])
        self.out = nn.Conv1d(3 * d, d * 2, 1)

    def forward(self, x):
        return self.out(torch.cat([b(x) for b in self.br], 1))


class Net(nn.Module):
    def __init__(self, c, heads=(2, 2, 3, 8)):
        super().__init__()
        self.u = MS(c)
        self.proj = nn.Linear(64, 128)
        self.tr = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(128, 4, 256, dropout=.1, batch_first=True, norm_first=True), 2)
        self.att = nn.Linear(128, 1)
        self.h = nn.ModuleList([nn.Linear(128, n) for n in heads])

    def forward(self, a, want_embed=False):
        z = self.u(a).transpose(1, 2)
        z = self.tr(self.proj(z))
        w = torch.softmax(self.att(z).squeeze(-1), -1)
        z = (w[..., None] * z).sum(1)
        out = [x(z) for x in self.h]
        return (out, z) if want_embed else out


def load_cache():
    X, y, ex, sub, rep = [], [], [], [], []
    for f in sorted(os.listdir(CACHE)):
        if not f.endswith('.npz'):
            continue
        d = np.load(os.path.join(CACHE, f), allow_pickle=True)
        ec = np.array([0 if l.endswith('_correct') else
                       (1 if l.endswith(('_toes', '_flexion')) else
                        (2 if l.endswith(('_supination', '_abduction')) else 3)) for l in d['label']], np.int64)
        X.append(d['X'])
        y.append(ec)
        ex.append(np.zeros(len(ec), np.int64) if str(d['exercise']) == 'rd' else np.ones(len(ec), np.int64))
        sub.append(np.array([str(d['subject'])] * len(ec)))
        rep.append(d['rep'])
    X = np.concatenate(X)
    y = np.concatenate(y); ex = np.concatenate(ex); sub = np.concatenate(sub); rep = np.concatenate(rep)
    return X.astype(np.float32), y, ex, sub, rep


def pooled(X, idx):
    t = torch.from_numpy(X[idx]).float()
    return nn.functional.avg_pool1d(t, 3, 3).numpy()


def run_fold(X, y, ex, sub, held, fold, seed=1, epochs=EPOCHS):
    te = np.isin(sub, held)
    tr = ~te
    Xtr = pooled(X, np.flatnonzero(tr)); Xte = pooled(X, np.flatnonzero(te))
    mu = Xtr.mean((0, 2), keepdims=True); sd = Xtr.std((0, 2), keepdims=True) + 1e-6
    Xtr = ((Xtr - mu) / sd).astype(np.float32); Xte = ((Xte - mu) / sd).astype(np.float32)
    ytr, ext, sxt = y[tr], ex[tr], sub[tr]
    yte, exe, sxe = y[te], ex[te], sub[te]
    flat_tr = ext * 4 + ytr
    w = []
    for c, n in enumerate((2, 2, 3, 8)):
        base = (ext if c == 0 else (ytr != 0).astype(int) if c == 1 else
                (ytr[ytr != 0] - 1) if c == 2 else flat_tr)
        cnt = np.bincount(base, minlength=n)
        w.append(torch.tensor(cnt.sum() / (n * np.maximum(cnt, 1)), dtype=torch.float32))
    torch.manual_seed(1000 * seed + fold); np.random.seed(1000 * seed + fold)
    net = Net(Xtr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr)
    t0 = time.time(); ep_times = []
    for ep in range(epochs):
        te0 = time.time()
        net.train()
        idx = np.random.permutation(len(Xtr))
        for i in range(0, len(idx), BATCH):
            b = idx[i:i + BATCH]
            a = Xt[b] + torch.randn(Xt[b].shape) * 0.02
            q = net(a)
            loss = (nn.functional.cross_entropy(q[0], torch.from_numpy(ext[b]), weight=w[0], label_smoothing=.05)
                    + nn.functional.cross_entropy(q[1], torch.from_numpy((ytr[b] != 0).astype(np.int64)), weight=w[1], label_smoothing=.05)
                    + nn.functional.cross_entropy(q[3], torch.from_numpy(flat_tr[b]), weight=w[3], label_smoothing=.05))
            wr = ytr[b] != 0
            if wr.any():
                loss = loss + nn.functional.cross_entropy(q[2][wr], torch.from_numpy(ytr[b][wr] - 1), weight=w[2], label_smoothing=.05)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2); opt.step()
        sch.step()
        ep_times.append(round(time.time() - te0, 1))
    net.eval()
    with torch.no_grad():
        q, emb = net(torch.from_numpy(Xte), want_embed=True)
        probs = [torch.softmax(x, 1).numpy() for x in q]
    wrong = yte != 0
    predw2 = probs[1][:, 1] >= 0.5
    predwflat = probs[3][:, [0, 4]].sum(1) < 0.5
    res = dict(fold=fold, held='|'.join(held), n_test=int(te.sum()), n_train=int(tr.sum()),
               secs=round(time.time() - t0, 1), epoch_secs=ep_times,
               L2=float(balanced_accuracy_score(wrong, predw2)),
               L2_flat=float(balanced_accuracy_score(wrong, predwflat)),
               L1=float(accuracy_score(exe, probs[0].argmax(1))))
    for nm, m in (('rd', exe == 0), ('rgs', exe == 1)):
        if m.sum() > 8:
            res['L2_' + nm] = float(balanced_accuracy_score(wrong[m], predw2[m]))
            wr = m & wrong
            res['n_L3_' + nm] = int(wr.sum())
            res['L3_' + nm] = float(balanced_accuracy_score(yte[wr] - 1, probs[2][wr].argmax(1))) if wr.sum() > 6 else None
    res['n_L3'] = int(wrong.sum())
    res['L3'] = float(balanced_accuracy_score(yte[wrong] - 1, probs[2][wrong].argmax(1))) if wrong.sum() > 6 else None
    res['conf_L2'] = float(np.mean(np.abs(probs[1][:, 1] - 0.5) * 2))
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, 'preds_f%d.npz' % fold), probs2=probs[1], probs3=probs[2],
                        probs4=probs[3], probs1=probs[0], y=yte, ex=exe, subject=sxe, emb=emb)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', default='all')
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--budget', type=float, default=90.0)
    a = ap.parse_args()
    X, y, ex, sub, rep = load_cache()
    subs = sorted(set(sub))
    print('windows', X.shape, 'subjects', len(subs), flush=True)
    folds = list(range(len(subs))) if a.folds == 'all' else [int(v) for v in a.folds.split(',')]
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    for k in folds:
        rf = os.path.join(OUT, 'fold%d.json' % k)
        if os.path.exists(rf):
            continue
        if time.time() - t0 > a.budget:
            print('budget stop at fold', k, flush=True); break
        res = run_fold(X, y, ex, sub, [subs[k]], k, epochs=a.epochs)
        json.dump(res, open(rf, 'w'), indent=1)
        print(json.dumps(res), flush=True)
    print('done folds:', len([f for f in os.listdir(OUT) if f.startswith('fold')]), 'of', len(subs))


if __name__ == '__main__':
    main()
