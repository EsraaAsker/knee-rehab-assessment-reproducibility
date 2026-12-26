# WHAT IT DOES: Inference + metrics for the IMU-only arms. Same rules and same probe as eval_port.py.
# FILE: experiments/experiment_14/eval1.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python eval1.py CONFIG FOLD MINUTES
#
"""Inference + metrics for the IMU-only arms. Same rules and same probe as eval_port.py."""
import argparse, json, pathlib
import numpy as np, torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from train1 import Net, DS, indices, WIDTH, WORK, PACK

ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=['infer', 'metrics'])
ap.add_argument('--config', default='modea')
ap.add_argument('--fold', type=int, default=0)
ap.add_argument('--minutes', type=float, default=1.5)
a = ap.parse_args()
F = a.fold
labels, tids, tr, va, te = indices(F)
stats = dict(np.load(PACK / f'stats_f{F}.npz'))
torch.manual_seed(1)
net = Net(WIDTH[a.config], emu=(a.config == 'emu'))
st = torch.load(WORK / f'best2_f{F}_{a.config}.pt', map_location='cpu', weights_only=False)
net.load_state_dict(st['model']); net.eval()
n = len(labels) * 4
out = WORK / f'infer_f{F}_{a.config}.npz'

if a.mode == 'infer':
    if out.exists():
        z = np.load(out); probs = z['probs']; emb = z['emb']; done = int(z['done'])
    else:
        probs = np.zeros((n, 16), np.float32); emb = np.zeros((n, WIDTH[a.config]), np.float32); done = 0
    dl = DataLoader(DS(np.arange(n), labels, stats), batch_size=64)
    with torch.no_grad():
        for i, (x, y) in enumerate(dl):
            s = i * 64
            if s + len(y) <= done:
                continue
            qs, _ = net(x)
            probs[s:s + len(y)] = np.concatenate([torch.softmax(q, 1).numpy() for q in qs], 1)
            z = net.tr(net.proj(net.u(x).transpose(1, 2)))
            w = torch.softmax(net.att(z).squeeze(-1), -1)
            emb[s:s + len(y)] = net.bott((w[..., None] * z).sum(1)).numpy()
            done = s + len(y)
    np.savez(out, probs=probs, emb=emb, done=np.array(done))
    print(f'{a.config} f{F}: infer {done}/{n} windows, ckpt epoch {st["epoch"]} inner_f1 {st["inner_f1"]:.4f}', flush=True)
else:
    z = np.load(out); assert int(z['done']) == n, 'infer incomplete'
    probs = z['probs'].reshape(len(labels), 4, 16).mean(1)
    emb = z['emb'].reshape(len(labels), 4, -1).mean(1)
    ex, ec = labels // 3, labels % 3
    wrong = ec != 0
    p3, p2, pE, p9 = probs[:, :3], probs[:, 3:5], probs[:, 5:7], probs[:, 7:16]
    predw2 = p2[:, 1] >= 0.5
    predw9 = p9[:, [0, 3, 6]].sum(1) < 0.5
    m = np.zeros(len(labels), bool); m[te] = True
    res = dict(cfg=a.config, ckpt_epoch=int(st['epoch']), inner_flat_macro_f1=float(st['inner_f1']),
               n_test_trials=int(m.sum()))
    res['L2'] = float(balanced_accuracy_score(wrong[m], predw2[m]))
    res['L2_flat'] = float(balanced_accuracy_score(wrong[m], predw9[m]))
    for nm, sel in (('C', ~wrong), ('E1', ec == 1), ('E2', ec == 2)):
        k = sel & m
        res[nm] = float((predw2[k] == wrong[k]).mean()) if k.sum() else None
    wr = m & wrong
    res['n_L3'] = int(wr.sum())
    res['L3'] = float(balanced_accuracy_score(ec[wr] - 1, pE[wr].argmax(1)))
    sq = wr & (ex == 0); gt = wr & (ex == 1)
    res['n_SqL3'] = int(sq.sum()); res['SqL3'] = float(balanced_accuracy_score(ec[sq] - 1, pE[sq].argmax(1)))
    res['n_ExtL3'] = int(gt.sum()); res['ExtL3'] = float(balanced_accuracy_score(ec[gt] - 1, pE[gt].argmax(1)))
    res['L1_exercise_acc'] = float(accuracy_score(ex[m], p3[m].argmax(1)))
    subj = np.array([int(str(t).split('/')[0].split('_')[1]) for t in tids])
    pr = PCA(n_components=min(50, emb.shape[1]), random_state=0).fit_transform(StandardScaler().fit_transform(emb))
    sc = cross_val_score(LogisticRegression(max_iter=2000), pr, subj,
                         cv=StratifiedKFold(5, shuffle=True, random_state=0), n_jobs=1)
    res['probe'] = float(sc.mean())
    json.dump(res, open(WORK / f'eval_f{F}_{a.config}.json', 'w'), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
