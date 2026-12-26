# WHAT IT DOES: Her network on the merged 24-channel shared representation. Configuration changes from the paper's model, recorded because the paper has to say them: * sensor slots: 4 of 8 (both thighs, both shins). The two posterior Kn
# FILE: training/merged_train.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""Her network on the merged 24-channel shared representation.

Configuration changes from the paper's model, recorded because the paper has to say them:
  * sensor slots: 4 of 8 (both thighs, both shins). The two posterior KneE-PAD sensors per
    segment are not used (see SENSOR_PAIRS.md).
  * channel count: 24 instead of 48 (IMU) or 56 (IMU + sEMG). The only layer whose input
    width follows from this is the first Conv1d inside MS (c -> 32); MS's output width is
    always 64, so the mode-A projection stays Linear(64, 128) and the rest of the network,
    including the parameter count of every later layer, is unchanged.
  * the sEMG branch is absent, so `use_emg=False` and the projection is Linear(64, 128).
  * label set: binary correct/wrong only. The four-head block is kept verbatim, but only
    the correct/wrong head (index 1) is trained; the exercise head, the parity head and the
    flat head receive no gradient because the merged label set has neither exercise nor
    error type as a target. The exercise question is answered separately by the probe.
  * everything else is inherited unchanged: AdamW 2e-4 / wd 1e-4, cosine over 25 epochs,
    batch 64, clip 2, label smoothing 0.05, input noise 0.02, avg_pool1d(3,3) -> 24 x 16,
    per-channel normalisation from training windows only.

Settings:
  k2g      train on all KneE-PAD, test on all GAITEX (no held-out subjects: zero-shot)
  g2k      the reverse
  pooled   five subject-disjoint folds over the pooled subjects; each fold trains on every
           remaining subject from BOTH datasets and is reported per dataset
  kp5      five subject-disjoint folds within KneE-PAD (the like-for-like reference)
  gx19     leave-one-subject-out within GAITEX (19 folds)

Resumable at epoch granularity: run with a time budget and it pauses and continues.
Usage: python3 merged_train.py <setting> [budget_seconds]
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference_model_phytmo_port import Net  # noqa

OUT = '/downloads/release/merged_runs'
EPOCHS = 25
BATCH = 64
CACHES = {'kp': '/downloads/release/cache_kneepad', 'gx': '/downloads/release/cache_gaitex'}


def load():
    X, Y, S, EX, DS = [], [], [], [], []
    for tag, cache in CACHES.items():
        for f in sorted(os.listdir(cache)):
            if not f.endswith('.npz'):
                continue
            d = np.load(os.path.join(cache, f), allow_pickle=True)
            for w in d['X']:
                X.append(w); Y.append(int(d['wrong'][0])); S.append(tag + ':' + str(d['subject']))
                EX.append(str(d['exercise'])); DS.append(tag)
    X = np.stack(X).astype('float32')
    X = nn.functional.avg_pool1d(torch.from_numpy(X), kernel_size=3, stride=3).numpy()
    return X, np.array(Y), np.array(S), np.array(EX), np.array(DS)


def folds_for(subjects, nfold, seed=1):
    subs = sorted(set(subjects))
    rng = np.random.RandomState(seed)
    rng.shuffle(subs)
    return [subs[i::nfold] for i in range(nfold)]


def plan_for(setting, S, DS):
    if setting == 'k2g':
        return [dict(name='k2g', train_mask=(DS == 'kp'), test_mask=(DS == 'gx'))]
    if setting == 'g2k':
        return [dict(name='g2k', train_mask=(DS == 'gx'), test_mask=(DS == 'kp'))]
    if setting == 'pooled':
        return [dict(name='pooled_f%d' % k, train_mask=~np.isin(S, held), test_mask=np.isin(S, held))
                for k, held in enumerate(folds_for(S, 5))]
    if setting == 'kp5':
        subs = S[DS == 'kp']
        out = []
        for k, held in enumerate(folds_for(subs, 5)):
            out.append(dict(name='kp5_f%d' % k, train_mask=(DS == 'kp') & ~np.isin(S, held),
                            test_mask=(DS == 'kp') & np.isin(S, held)))
        return out
    if setting == 'kp_gx':
        # the ablation: identical folds, seed and schedule to kp5, and the ONLY change is
        # that all GAITEX repetitions are added to the training set. Test set is unchanged.
        subs = S[DS == 'kp']
        out = []
        for k, held in enumerate(folds_for(subs, 5)):
            out.append(dict(name='kp_gx_f%d' % k,
                            train_mask=((DS == 'kp') & ~np.isin(S, held)) | (DS == 'gx'),
                            test_mask=(DS == 'kp') & np.isin(S, held)))
        return out
    if setting == 'gx19':
        subs = S[DS == 'gx']
        out = []
        for k, held in enumerate(folds_for(subs, len(set(subs)), seed=7)):
            out.append(dict(name='gx19_f%d' % k, train_mask=(DS == 'gx') & ~np.isin(S, held),
                            test_mask=(DS == 'gx') & np.isin(S, held)))
        return out
    raise SystemExit('unknown setting ' + setting)


def run_job(X, Y, S, EX, DS, job, budget, t_start):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(OUT, 'ck'), exist_ok=True)
    os.makedirs(os.path.join(OUT, 'preds'), exist_ok=True)
    name = job['name']
    res_path = os.path.join(OUT, 'results.jsonl')
    done = set()
    if os.path.exists(res_path):
        for line in open(res_path):
            try:
                done.add(json.loads(line)['name'])
            except Exception:
                pass
    if name in done:
        return 'done'
    tr, te = job['train_mask'], job['test_mask']
    mu = X[tr].mean((0, 2), keepdims=True); sd = X[tr].std((0, 2), keepdims=True) + 1e-6
    Xn = ((X - mu) / sd).astype('float32')
    torch.manual_seed(1000 + hash(name) % 1000); np.random.seed(1000 + hash(name) % 1000)
    net = Net(X.shape[1]); opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    ck = os.path.join(OUT, 'ck', name + '.pt')
    start_ep = 0
    if os.path.exists(ck):
        st = torch.load(ck, weights_only=False)
        net.load_state_dict(st['m']); opt.load_state_dict(st['o'])
        torch.set_rng_state(st['torch_rng']); np.random.set_state(st['np_rng']); start_ep = st['ep']
    y = torch.from_numpy(Y)
    idx = np.flatnonzero(tr)
    t0 = time.time()
    for ep in range(start_ep, EPOCHS):
        if time.time() - t_start > budget:
            torch.save({'m': net.state_dict(), 'o': opt.state_dict(), 'ep': ep,
                        'torch_rng': torch.get_rng_state(), 'np_rng': np.random.get_state()}, ck)
            print('%s paused at epoch %d/%d' % (name, ep, EPOCHS), flush=True)
            return 'paused'
        net.train(); np.random.shuffle(idx)
        for i in range(0, len(idx), BATCH):
            b = idx[i:i + BATCH]
            a = torch.from_numpy(Xn[b]).float() + torch.randn_like(torch.from_numpy(Xn[b]).float()) * 0.02
            qs = net(a)
            loss = nn.functional.cross_entropy(qs[1], y[b], label_smoothing=.05)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2); opt.step()
        sch.step()
    net.eval()
    with torch.no_grad():
        out = []
        ti = np.flatnonzero(te)
        for i in range(0, len(ti), 256):
            b = ti[i:i + 256]
            out.append(net(torch.from_numpy(Xn[b]).float())[1].softmax(1).numpy())
    p = np.concatenate(out)
    yt = Y[te]
    ba = balanced_accuracy_score(yt, p.argmax(1))
    np.savez_compressed(os.path.join(OUT, 'preds', name + '.npz'), p=p, y=yt,
                        subject=S[te], exercise=EX[te], dataset=DS[te])
    row = dict(name=name, n_test=int(te.sum()), n_train=int(tr.sum()), ba=float(ba),
               secs=round(time.time() - t0, 1), epochs=EPOCHS)
    with open(res_path, 'a') as f:
        f.write(json.dumps(row) + '\n')
    os.remove(ck)
    print(json.dumps(row), flush=True)
    return 'done'


def main():
    setting = sys.argv[1]
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 90.0
    t_start = time.time()
    X, Y, S, EX, DS = load()
    print('X', X.shape, 'wrong rate %.3f' % Y.mean(), flush=True)
    for job in plan_for(setting, S, DS):
        if run_job(X, Y, S, EX, DS, job, budget, t_start) == 'paused':
            return
    print('COMPLETE', setting)


if __name__ == '__main__':
    main()
