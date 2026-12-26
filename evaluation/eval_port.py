# WHAT IT DOES: Evaluate the streaming port of her architecture: her rules and ours, same table.
# FILE: evaluation/eval_port.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# ENVIRONMENT: PORT_FOLD, PORT_RAW, PORT_SPLITS, PORT_WORK
# INVOKE: python eval_port.py CKPT CONFIG MINUTES
#
"""Evaluate the streaming port of her architecture: her rules and ours, same table."""
import argparse, json, os, time
import numpy as np, torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from port2 import DS, Net, indices, PACK, WORK

import pathlib
WORK = pathlib.Path(os.environ.get('PORT_WORK', '/downloads/exp/port'))
RAW = pathlib.Path(os.environ.get('PORT_RAW', '/downloads/raw/dataset'))
SPLITS = pathlib.Path(os.environ.get('PORT_SPLITS', '/downloads'))
FOLD = int(os.environ.get('PORT_FOLD', '0'))
SPLIT = SPLITS / f'subject_independent_fold{FOLD}.json'

CFG = {'base': 128, 'loo': 128, 'w16': 16, 'w64': 64, 'modea': 128}


def sfx(ckpt):
    return '' if ckpt == 'best' else f'_{ckpt}'


def load(cfg, ckpt='best'):
    which = 'loo' if cfg == 'loo' else 'base'
    labels, tids, tr, va, te = indices(which)
    stats = np.load(PACK / f'stats_f{FOLD}_{which}.npz')
    net = Net(CFG[cfg], use_emg=(cfg != 'modea'))
    st = torch.load(WORK / f'{ckpt}2_f{FOLD}_{cfg}.pt', map_location='cpu', weights_only=False)
    net.load_state_dict(st['model']); net.eval()
    return net, which, labels, tids, tr, va, te, stats, st


def infer(cfg, minutes, ckpt='best'):
    net, which, labels, tids, tr, va, te, stats, st = load(cfg, ckpt)
    print(f'{cfg}: checkpoint epoch {st["epoch"]} inner_flat_macro_f1 {st.get("inner_f1", float("nan")):.4f}', flush=True)
    n = len(labels) * 4
    out = WORK / f'infer_f{FOLD}_{cfg}{sfx(ckpt)}.npz'
    if out.exists():
        z = np.load(out); probs = z['probs']; emb = z['emb']; done = int(z['done'])
    else:
        probs = np.zeros((n, 16), np.float32); emb = np.zeros((n, CFG[cfg]), np.float32); done = 0
    dl = DataLoader(DS(which, np.arange(n), labels, stats), batch_size=64)
    t_end = time.time() + minutes * 60
    with torch.no_grad():
        for i, (a, b, y) in enumerate(dl):
            s = i * 64
            if s + len(y) <= done:
                continue
            if time.time() > t_end:
                print(f'time budget at window {s}/{n}', flush=True); break
            qs, zz = net(a, b, want_embed=True)
            probs[s:s + len(y)] = np.concatenate([torch.softmax(q, 1).numpy() for q in qs], 1)
            emb[s:s + len(y)] = zz.numpy()
            done = s + len(y)
    np.savez(out, probs=probs, emb=emb, done=np.array(done))
    print(f'infer {done}/{n} windows saved', flush=True)


def metrics(cfg, ckpt='best'):
    net, which, labels, tids, tr, va, te, stats, st = load(cfg, ckpt)
    z = np.load(WORK / f'infer_f{FOLD}_{cfg}{sfx(ckpt)}.npz'); done = int(z['done']); n = len(labels) * 4
    assert done == n, f'infer incomplete {done}/{n}'
    probs = z['probs'].reshape(len(labels), 4, 16).mean(1)   # trial-level mean of the 4 window distributions
    emb = z['emb'].reshape(len(labels), 4, -1).mean(1)
    ex, ec = labels // 3, labels % 3
    wrong = ec != 0
    p3, p2, pE, p9 = probs[:, :3], probs[:, 3:5], probs[:, 5:7], probs[:, 7:16]
    # Her L2 head is ["Correct", "Wrong"], so column 1 is p(Wrong).
    predw2 = p2[:, 1] >= 0.5                 # her rule: argmax of the 2-class head
    predw9 = p9[:, [0, 3, 6]].sum(1) < 0.5   # our rule: flat head collapsed to p(correct), threshold 0.5
    m = np.zeros(len(labels), bool); m[te] = True
    res = dict(rules={'L2': 'her 2-class head, argmax (class 1 = Wrong)',
                      'L2_flat': 'our rule: flat 9-way head collapsed to p_correct, threshold 0.5',
                      'C_E1_E2': 'recall, from the L2 head', 'L3': 'L3 head argmax on truly-wrong trials'},
               cfg=cfg, ckpt_epoch=int(st['epoch']), inner_flat_macro_f1=float(st.get('inner_f1', np.nan)),
               n_test_trials=int(m.sum()), n_test_subjects=int(len({str(t).split('/')[0] for t in tids[te]})))
    res['L2'] = float(balanced_accuracy_score(wrong[m], predw2[m]))
    res['L2_flat'] = float(balanced_accuracy_score(wrong[m], predw9[m]))
    for nm, sel in (('C', ~wrong), ('E1', ec == 1), ('E2', ec == 2)):
        k = sel & m
        res[nm] = float((predw2[k] == wrong[k]).mean()) if k.sum() else None
    rec_w = (res['E1'] * (ec[m] == 1).sum() + res['E2'] * (ec[m] == 2).sum()) / wrong[m].sum()
    res['L2_check_mean_of_recalls'] = float(0.5 * (res['C'] + rec_w))
    wr = m & wrong
    res['n_L3'] = int(wr.sum())
    res['L3'] = float(balanced_accuracy_score(ec[wr] - 1, pE[wr].argmax(1))) if wr.sum() else None
    sq = wr & (ex == 0)
    res['n_SqL3'] = int(sq.sum())
    res['SqL3'] = float(balanced_accuracy_score(ec[sq] - 1, pE[sq].argmax(1))) if sq.sum() else None
    gt = wr & (ex == 1)
    res['n_ExtL3'] = int(gt.sum())
    res['ExtL3'] = float(balanced_accuracy_score(ec[gt] - 1, pE[gt].argmax(1))) if gt.sum() else None
    res['L1_exercise_acc'] = float(accuracy_score(ex[m], p3[m].argmax(1)))
    subj = np.array([int(str(t).split('/')[0].split('_')[1]) for t in tids])
    pr = PCA(n_components=min(50, emb.shape[1]), random_state=0).fit_transform(StandardScaler().fit_transform(emb))
    sc = cross_val_score(LogisticRegression(max_iter=2000), pr, subj,
                         cv=StratifiedKFold(5, shuffle=True, random_state=0), n_jobs=1)
    res['probe'] = float(sc.mean()); res['probe_chance'] = float(1 / len(np.unique(subj)))
    json.dump(res, open(WORK / f'eval_f{FOLD}_{cfg}{sfx(ckpt)}.json', 'w'), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['infer', 'metrics'])
    ap.add_argument('--config', default='base', choices=list(CFG))
    ap.add_argument('--minutes', type=float, default=2.0)
    ap.add_argument('--ckpt', default='best')
    a = ap.parse_args()
    infer(a.config, a.minutes, a.ckpt) if a.mode == 'infer' else metrics(a.config, a.ckpt)
