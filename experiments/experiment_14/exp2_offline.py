# WHAT IT DOES: Experiment 2 (offline half): width x aggregation interaction, all arms, same folds. Arms and what differs: modea width 128, IMU only (archived) w16imu width 16, IMU only (new run, this task) w16 width 16, IMU+EMG (archiv
# FILE: experiments/experiment_14/exp2_offline.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python exp2_offline.py
#
"""Experiment 2 (offline half): width x aggregation interaction, all arms, same folds.

Arms and what differs:
  modea   width 128, IMU only          (archived)
  w16imu  width  16, IMU only          (new run, this task)
  w16     width  16, IMU+EMG           (archived; differs from modea in width AND input)
  emu     width 128, IMU only + per-unit path (new)
Aggregation is applied at the decision layer to each arm's saved per-window distributions.
"""
import json, pathlib
import numpy as np
from sklearn.metrics import balanced_accuracy_score as bacc

D = pathlib.Path('/downloads'); PACK = pathlib.Path('/downloads/exp/port/pack')
labels = np.load(PACK / 'labels_base.npy')
tids = np.array([str(t) for t in np.load(PACK / 'tids_base.npy', allow_pickle=True)])
idx = {t: i for i, t in enumerate(tids)}
ex, ec = labels // 3, labels % 3
wrong = ec != 0
SPL = {F: json.load(open(D / f'splits/subject_independent_fold{F}.json')) for F in range(5)}
TE = {F: np.array([idx[t] for t in SPL[F]['test']]) for F in range(5)}
VA = {F: np.array([idx[t] for t in SPL[F]['inner_val']]) for F in range(5)}
ARMS = {'modea': 'infer_f{F}_modea.npz', 'w16imu': 'infer_f{F}_w16imu.npz',
        'w16_emg': 'infer_f{F}_w16.npz', 'emu': 'infer_f{F}_emu.npz', 'w64imu': 'infer_f{F}_w64imu.npz'}

def load(cfg, F):
    p = D / ARMS[cfg].format(F=F)
    if not p.exists(): return None
    return np.load(p)['probs'].reshape(len(labels), 4, 16)

def decisions(pw):
    out = {}; wp = pw.argmax(2); conf = pw.max(2); n = len(pw); ar = np.arange(n)
    out['mean'] = pw.mean(1).argmax(1)
    out['maxconf'] = wp[ar, conf.argmax(1)]
    return out

def sc(y, pred, mask):
    if mask.sum() == 0 or len(np.unique(y[mask])) < 2: return float('nan')
    return float(bacc(y[mask], pred[mask]))

rows = []
for cfg in ARMS:
    folds = [F for F in range(5) if load(cfg, F) is not None]
    for F in folds:
        pr = load(cfg, F); te, va = TE[F], VA[F]
        p3, p2, p9, p1 = pr[:, :, 5:7], pr[:, :, 3:5], pr[:, :, 7:16], pr[:, :, 0:3]
        for rule in ('mean', 'maxconf'):
            d3, d2, d9, d1 = decisions(p3)[rule], decisions(p2)[rule], decisions(p9)[rule], decisions(p1)[rule]
            sq = te[wrong[te] & (ex[te] == 0)]; gt = te[wrong[te] & (ex[te] == 1)]; wr = te[wrong[te]]
            ivs = va[wrong[va] & (ex[va] == 0)]
            rows.append(dict(cfg=cfg, fold=F, rule=rule,
                             L1=float((d1[te] == ex[te]).mean()),
                             L2=sc(wrong[te].astype(int), d2[te], np.ones(len(te), bool)),
                             L2_flat=sc(wrong[te].astype(int), (d9[te] == 0).astype(int), np.ones(len(te), bool)),
                             L3=sc(ec[wr] - 1, d3[wr], np.ones(len(wr), bool)),
                             SqL3=sc(ec[sq] - 1, d3[sq], np.ones(len(sq), bool)),
                             ExtL3=sc(ec[gt] - 1, d3[gt], np.ones(len(gt), bool)),
                             SqL3_inner=sc(ec[ivs] - 1, d3[ivs], np.ones(len(ivs), bool))))
summary = {}
for cfg in ARMS:
    rs = [r for r in rows if r['cfg'] == cfg]
    if not rs: continue
    folds = sorted({r['fold'] for r in rs})
    s = {}
    for rule in ('mean', 'maxconf'):
        for k in ('L1', 'L2', 'L2_flat', 'L3', 'SqL3', 'ExtL3'):
            v = [r[k] for r in rs if r['rule'] == rule]
            s[f'{k}_{rule}'] = [round(float(np.mean(v)), 4), round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None]
    d = {}
    for k in ('SqL3', 'ExtL3', 'L2', 'L2_flat', 'L3', 'L1'):
        ds = []
        for F in folds:
            a = [r for r in rs if r['fold'] == F and r['rule'] == 'mean'][0][k]
            b = [r for r in rs if r['fold'] == F and r['rule'] == 'maxconf'][0][k]
            ds.append(round(b - a, 4))
        d[k] = dict(per_fold=ds, mean=round(float(np.mean(ds)), 4),
                    sd=round(float(np.std(ds, ddof=1)), 4) if len(ds) > 1 else None,
                    positive=int(sum(x > 0 for x in ds)), n=len(ds))
    # inner-validation rule choice (squat)
    picks = []
    for F in folds:
        a = [r for r in rs if r['fold'] == F and r['rule'] == 'mean'][0]
        b = [r for r in rs if r['fold'] == F and r['rule'] == 'maxconf'][0]
        pick = 'maxconf' if b['SqL3_inner'] > a['SqL3_inner'] else 'mean'
        picks.append(dict(fold=F, picked=pick, test_picked=(b if pick == 'maxconf' else a)['SqL3'], test_mean=a['SqL3']))
    summary[cfg] = dict(folds=folds, means=s, agg_delta=d, inner_pick=picks,
                        picked_mean_SqL3=round(float(np.mean([p['test_picked'] for p in picks])), 4))
json.dump(summary, open('/downloads/exp/results/exp2_summary.json', 'w'), indent=1)
for cfg, v in summary.items():
    print(cfg, 'folds', v['folds'], 'SqL3 mean', v['means']['SqL3_mean'], 'maxconf', v['means']['SqL3_maxconf'],
          'delta', v['agg_delta']['SqL3'], '| ExtL3', v['means']['ExtL3_mean'], '->', v['means']['ExtL3_maxconf'],
          '| L2', v['means']['L2_mean'], '| picked', v['picked_mean_SqL3'])
