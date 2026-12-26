# WHAT IT DOES: Sensor-subset sensitivity sweep on PHYTMO. Not a placement study. No dataset here moves a sensor on the same participant, so a subset result says which positions carry the signal for that movement, and nothing about wher
# FILE: training/sweep.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""Sensor-subset sensitivity sweep on PHYTMO.

Not a placement study. No dataset here moves a sensor on the same participant, so a
subset result says which positions carry the signal for that movement, and nothing
about where a sensor should be worn.

Design: every non-empty subset of the four sensors (Lshin, Lthigh, Rshin, Rthigh),
evaluated separately for each exercise, on the same leave-one-subject-out folds as
the main port (fold membership fixed by RandomState(1) over all 30 participants).
Base arm only, same protocol as the port otherwise: per-channel normalisation on
train-fold windows, 25 epochs, batch 64, AdamW 2e-4 / wd 1e-4, cosine, clip 2,
label smoothing 0.05, input noise 0.02, L2 head only scored.

Order: four singles, all four, six pairs, four triples.
"""
import os, sys, json, time
import itertools
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Net  # noqa
import train_grid as tg  # noqa

OUT = '/downloads/phytmo_port/sweep'
SENSORS = ['Lshin', 'Lthigh', 'Rshin', 'Rthigh']
EPOCHS = 25
BATCH = 64


def subsets_ordered():
    names = ['Lshin', 'Lthigh', 'Rshin', 'Rthigh']
    out = [(s,) for s in names]
    out.append(tuple(names))
    for a, b in itertools.combinations(names, 2):
        out.append((a, b))
    for c in itertools.combinations(names, 3):
        out.append(c)
    return out


def chan_idx(subset):
    idx = []
    for s in subset:
        i = SENSORS.index(s)
        idx.extend(range(6 * i, 6 * i + 6))
    return idx


def main():
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0
    t_start = time.time()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(OUT, 'ck'), exist_ok=True)
    res_path = os.path.join(OUT, 'sweep_results.csv')
    done = set()
    if os.path.exists(res_path):
        import csv
        for r in csv.DictReader(open(res_path)):
            done.add((r['exercise'], r['subset'], int(r['fold'])))
    X, Y, S, EX = tg.load()
    folds = tg.folds_for(S, 1)          # same partition as the main port
    plan = []
    for ex in ('SQT', 'KFE'):
        for sub in subsets_ordered():
            for k in range(5):
                plan.append((ex, sub, k))
    hdr = not os.path.exists(res_path)
    for ex, sub, k in plan:
        key = '%s_%s_f%d' % (ex, '-'.join(sub), k)
        if (ex, '-'.join(sub), k) in done:
            continue
        if time.time() - t_start > budget and False:
            print('budget reached; %d of %d runs done' % (len(done), len(plan)), flush=True)
            return
        m = (EX == ex)
        Xe, Ye, Se = X[m][:, chan_idx(sub), :], Y[m], S[m]
        held = folds[k]
        te = np.isin(Se, held)
        tr = ~te
        if te.sum() < 20 or tr.sum() < 200:
            continue
        mu = Xe[tr].mean((0, 2), keepdims=True)
        sd = Xe[tr].std((0, 2), keepdims=True) + 1e-6
        Xn = ((Xe - mu) / sd).astype('float32')
        torch.manual_seed(1000 + k)
        np.random.seed(1000 + k)
        net = Net(Xn.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
        y2 = torch.from_numpy(Ye % 2)
        idx = np.flatnonzero(tr)
        t0 = time.time()
        ck = os.path.join(OUT, 'ck', key + '.pt')
        start_ep = 0
        if os.path.exists(ck):
            st = torch.load(ck, weights_only=False)
            net.load_state_dict(st['m']); opt.load_state_dict(st['o']); sch.load_state_dict(st['s'])
            torch.set_rng_state(st['trng']); np.random.set_state(st['nrng']); start_ep = st['ep']
        paused = False
        for ep in range(start_ep, EPOCHS):
            if time.time() - t_start > budget:
                torch.save({'m': net.state_dict(), 'o': opt.state_dict(), 's': sch.state_dict(),
                            'trng': torch.get_rng_state(), 'nrng': np.random.get_state(), 'ep': ep}, ck)
                print('paused %s at epoch %d' % (key, ep), flush=True)
                return
            net.train()
            np.random.shuffle(idx)
            for i in range(0, len(idx), BATCH):
                b = idx[i:i + BATCH]
                a = torch.from_numpy(Xn[b]).float()
                a = a + torch.randn_like(a) * 0.02
                qs = net(a)
                loss = nn.functional.cross_entropy(qs[1], y2[b], label_smoothing=.05)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2); opt.step()
            sch.step()
        if os.path.exists(ck): os.remove(ck)
        net.eval()
        with torch.no_grad():
            p = []
            for i in range(0, int(te.sum()), 256):
                b = np.flatnonzero(te)[i:i + 256]
                p.append(net(torch.from_numpy(Xn[b]).float())[1].softmax(1).numpy())
        p = np.concatenate(p).argmax(1)
        ba = balanced_accuracy_score(Ye[te] % 2, p)
        row = dict(exercise=ex, subset='-'.join(sub), n_sensors=len(sub), fold=k,
                   n_test=int(te.sum()), ba_l2=float(ba), secs=round(time.time() - t0, 1))
        with open(res_path, 'a') as f:
            if hdr:
                f.write(','.join(row.keys()) + '\n'); hdr = False
            f.write(','.join(str(v) for v in row.values()) + '\n')
        print(json.dumps(row), flush=True)
    print('SWEEP COMPLETE', flush=True)


if __name__ == '__main__':
    main()
