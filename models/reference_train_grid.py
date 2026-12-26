# WHAT IT DOES: Train the ported network on PHYTMO: base and per-participant standardised arms. Protocol (all inherited from the source recipe unless a README adaptation says otherwise): * five subject-disjoint folds, fold membership fr
# FILE: models/reference_train_grid.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""Train the ported network on PHYTMO: base and per-participant standardised arms.

Protocol (all inherited from the source recipe unless a README adaptation says
otherwise):
  * five subject-disjoint folds, fold membership from np.random.RandomState(partition_seed)
    over the sorted subject list, subjects[i::5]
  * batch 64, AdamW lr 2e-4 weight decay 1e-4, cosine schedule over the epoch budget,
    gradient clipping at 2, label smoothing 0.05, 25 epochs, input noise sigma 0.02
  * loss = CE(head 0, exercise) + CE(head 1, correct-vs-wrong) + CE(head 3, flat four)
    head 2 receives no gradient (kept for parity with the source model)
  * base arm: per-channel mean/std computed on TRAIN-FOLD windows only
  * z arm: per-channel mean/std computed per participant over that participant's own
    windows, train and test alike, labels never used

Every fold-run is a job.  Jobs are resumable at epoch granularity (model, optimiser,
and both RNG states are checkpointed), so the whole grid can be driven in short
slices on a machine with a hard per-call time limit.
"""
import os
import sys
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Net  # noqa

CACHE = '/downloads/phytmo_port/cache'
OUT = '/downloads/phytmo_port/results'
NFOLD = 5
EPOCHS = 25
BATCH = 64


def load(cache=CACHE):
    X, Y, S, EX = [], [], [], []
    for f in sorted(os.listdir(cache)):
        if not f.endswith('.npz'):
            continue
        d = np.load(os.path.join(cache, f), allow_pickle=True)
        ex = str(d['exercise'])
        lab = int(d['label'])
        flat = (0 if ex == 'SQT' else 2) + lab
        for w in d['X']:
            X.append(w); Y.append(flat); S.append(str(d['subject'])); EX.append(ex)
    X = np.stack(X).astype('float32')
    Y = np.array(Y); S = np.array(S); EX = np.array(EX)
    X = nn.functional.avg_pool1d(torch.from_numpy(X), kernel_size=3, stride=3).numpy()
    return X, Y, S, EX


def folds_for(S, partition_seed, nfold=NFOLD):
    subs = sorted(set(S))
    rng = np.random.RandomState(partition_seed)
    rng.shuffle(subs)
    return [subs[i::nfold] for i in range(nfold)]


def key(part, arm, tseed, k):
    return 'p%d_%s_s%d_f%d' % (part, arm, tseed, k)


def run_job(X, Y, S, EX, folds, part, arm, tseed, k, budget, t_start):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(OUT, 'ck'), exist_ok=True)
    os.makedirs(os.path.join(OUT, 'preds'), exist_ok=True)
    kk = key(part, arm, tseed, k)
    res_path = os.path.join(OUT, 'results.jsonl')
    done = set()
    if os.path.exists(res_path):
        for line in open(res_path):
            try:
                done.add(json.loads(line)['key'])
            except Exception:
                pass
    if kk in done:
        return 'done'

    held = folds[k]
    te = np.isin(S, held)
    tr = ~te
    if arm == 'zarm':
        Xn = X.copy()
        for s_ in np.unique(S):
            m = S == s_
            mu = X[m].mean((0, 2), keepdims=True)
            sd = X[m].std((0, 2), keepdims=True) + 1e-6
            Xn[m] = ((X[m] - mu) / sd).astype('float32')
    else:
        mu = X[tr].mean((0, 2), keepdims=True)
        sd = X[tr].std((0, 2), keepdims=True) + 1e-6
        Xn = ((X - mu) / sd).astype('float32')

    torch.manual_seed(1000 * tseed + k)
    np.random.seed(1000 * tseed + k)
    net = Net(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    ck = os.path.join(OUT, 'ck', kk + '.pt')
    start_ep = 0
    if os.path.exists(ck):
        st = torch.load(ck, weights_only=False)
        net.load_state_dict(st['m']); opt.load_state_dict(st['o'])
        torch.set_rng_state(st['torch_rng']); np.random.set_state(st['np_rng'])
        start_ep = st['ep']
    y1 = torch.from_numpy(Y // 2)
    y2 = torch.from_numpy(Y % 2)
    y4 = torch.from_numpy(Y)
    idx = np.flatnonzero(tr)
    t0 = time.time()
    for ep in range(start_ep, EPOCHS):
        if time.time() - t_start > budget:
            torch.save({'m': net.state_dict(), 'o': opt.state_dict(), 'ep': ep,
                        'torch_rng': torch.get_rng_state(), 'np_rng': np.random.get_state()}, ck)
            print('%s paused at epoch %d/%d' % (kk, ep, EPOCHS), flush=True)
            return 'paused'
        net.train()
        np.random.shuffle(idx)
        for i in range(0, len(idx), BATCH):
            b = idx[i:i + BATCH]
            a = torch.from_numpy(Xn[b]).float()
            a = a + torch.randn_like(a) * 0.02
            qs = net(a)
            loss = (nn.functional.cross_entropy(qs[0], y1[b], label_smoothing=.05)
                    + nn.functional.cross_entropy(qs[1], y2[b], label_smoothing=.05)
                    + nn.functional.cross_entropy(qs[3], y4[b], label_smoothing=.05))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2); opt.step()
        sch.step()
    net.eval()
    with torch.no_grad():
        o2, o4 = [], []
        for i in range(0, int(te.sum()), 256):
            b = np.flatnonzero(te)[i:i + 256]
            q = net(torch.from_numpy(Xn[b]).float())
            o2.append(q[1].softmax(1).numpy()); o4.append(q[3].softmax(1).numpy())
    p2 = np.concatenate(o2); p4 = np.concatenate(o4)
    yt = Y[te]; ex_te = EX[te]; sub_te = S[te]
    lab2 = (yt % 2)
    ba2 = balanced_accuracy_score(lab2, p2.argmax(1))
    ba4 = balanced_accuracy_score(yt, p4.argmax(1))
    sq = ex_te == 'SQT'; kf = ex_te == 'KFE'
    ba_sq = balanced_accuracy_score(lab2[sq], p2.argmax(1)[sq]) if sq.sum() > 10 else float('nan')
    ba_kf = balanced_accuracy_score(lab2[kf], p2.argmax(1)[kf]) if kf.sum() > 10 else float('nan')
    np.savez_compressed(os.path.join(OUT, 'preds', kk + '.npz'), p2=p2, p4=p4, y=lab2,
                        y4=yt, subject=sub_te, exercise=ex_te)
    row = dict(key=kk, part=part, arm=arm, tseed=tseed, fold=k, subjects='|'.join(map(str, held)),
               n_test=int(te.sum()), n_train=int(tr.sum()), ba_l2=float(ba2), ba_l2_SQT=float(ba_sq),
               ba_l2_KFE=float(ba_kf), ba_flat4=float(ba4), secs=round(time.time() - t0, 1),
               epochs=EPOCHS)
    with open(res_path, 'a') as f:
        f.write(json.dumps(row) + '\n')
    os.remove(ck)
    print(json.dumps(row), flush=True)
    return 'done'


def main():
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0
    parts = sys.argv[2] if len(sys.argv) > 2 else '1'
    t_start = time.time()
    X, Y, S, EX = load()
    print('X', X.shape, 'Y', Y.shape, 'subjects', len(set(S)), flush=True)
    plan = []
    for p in parts.split(','):
        p = int(p)
        if p == 1:      # reproduce: partition seed 1, training seed 1
            folds = folds_for(S, 1)
            for k in range(NFOLD):
                for arm in ('base', 'zarm'):
                    plan.append((folds, 1, arm, 1, k))
        elif p == 2:    # second seed: same folds, new training seed
            folds = folds_for(S, 1)
            for k in range(NFOLD):
                for arm in ('base', 'zarm'):
                    plan.append((folds, 2, arm, 2, k))
        elif p == 3:    # optional: fresh partition (new subject split), training seed 3
            folds = folds_for(S, 2)
            for k in range(NFOLD):
                for arm in ('base', 'zarm'):
                    plan.append((folds, 3, arm, 3, k))
    for folds, part, arm, tseed, k in plan:
        st = run_job(X, Y, S, EX, folds, part, arm, tseed, k, budget, t_start)
        if st == 'paused':
            return
    print('PLAN COMPLETE for parts', parts)


if __name__ == '__main__':
    main()
