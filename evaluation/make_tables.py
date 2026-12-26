# WHAT IT DOES: Build the write-up tables for the three XAI-driven accuracy experiments.
# FILE: evaluation/make_tables.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""Build the write-up tables for the three XAI-driven accuracy experiments."""
import csv, json, pathlib
import numpy as np

D = pathlib.Path('/downloads'); OUT = pathlib.Path('/downloads/exp/results'); OUT.mkdir(parents=True, exist_ok=True)
PACK = pathlib.Path('/downloads/exp/port/pack')
labels = np.load(PACK / 'labels_base.npy')
tids = np.array([str(t) for t in np.load(PACK / 'tids_base.npy', allow_pickle=True)])
idx = {t: i for i, t in enumerate(tids)}
ex, ec = labels // 3, labels % 3
wrong = ec != 0
SPL = {F: json.load(open(D / f'splits/subject_independent_fold{F}.json')) for F in range(5)}
TE = {F: np.array([idx[t] for t in SPL[F]['test']]) for F in range(5)}
VA = {F: np.array([idx[t] for t in SPL[F]['inner_val']]) for F in range(5)}

ARMS = {
    'base_128_emg': [f'/downloads/baseart/base_artifacts/eval_f{i}_base.json' for i in range(5)],
    'modea_128_imu': [f'/downloads/eval_f{i}_modea.json' for i in range(5)],
    'w16_16_emg': [f'/downloads/eval_f{i}_w16.json' for i in range(5)],
    'w16imu_16_imu': [f'/downloads/exp/port/eval_f{i}_w16.json' for i in range(5)],
    'emu_128_imu_aux': [f'/downloads/exp/port/eval_f{i}_emu.json' for i in range(5)],
    'w64imu_64_imu': [f'/downloads/exp/port/eval_f{i}_w64.json' for i in range(5)],
}
NPZ = {'modea_128_imu': D / 'infer_f{F}_modea.npz', 'w16_16_emg': D / 'infer_f{F}_w16.npz',
       'w16imu_16_imu': D / 'infer_f{F}_w16imu.npz', 'emu_128_imu_aux': D / 'infer_f{F}_emu.npz',
       'w64imu_64_imu': D / 'infer_f{F}_w64imu.npz', 'base_128_emg': D / 'infer_f{F}_base.npz'}

# ---- table 1: archived-rule metrics per arm per fold ----
rows = []
for arm, files in ARMS.items():
    for F, p in enumerate(files):
        if not pathlib.Path(p).exists(): continue
        d = json.load(open(p))
        rows.append(dict(arm=arm, fold=F, ckpt_epoch=d['ckpt_epoch'], L1=d['L1_exercise_acc'], L2=d['L2'],
                         L2_flat=d['L2_flat'], L3=d['L3'], SqL3=d['SqL3'], ExtL3=d['ExtL3'], probe=d['probe']))
with open(OUT / 'per_fold_arms.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# ---- table 2: aggregation rules, fixed and inner-validation-chosen ----
from sklearn.metrics import balanced_accuracy_score as bacc
def dec(pw):
    wp = pw.argmax(2); conf = pw.max(2); ar = np.arange(len(pw))
    return {'mean': pw.mean(1).argmax(1), 'maxconf': wp[ar, conf.argmax(1)]}
def sc(y, pred, mask):
    if mask.sum() == 0 or len(np.unique(y[mask])) < 2: return float('nan')
    return float(bacc(y[mask], pred[mask]))
rows2 = []
for arm, tmpl in NPZ.items():
    for F in range(5):
        p = pathlib.Path(str(tmpl).format(F=F))
        if not p.exists(): continue
        pr = np.load(p)['probs'].reshape(len(labels), 4, 16)
        te, va = TE[F], VA[F]
        sq = te[wrong[te] & (ex[te] == 0)]; gt = te[wrong[te] & (ex[te] == 1)]; wr = te[wrong[te]]
        ivs = va[wrong[va] & (ex[va] == 0)]
        r = dict(arm=arm, fold=F)
        for rule in ('mean', 'maxconf'):
            d3 = dec(pr[:, :, 5:7])[rule]; d2 = dec(pr[:, :, 3:5])[rule]; d9 = dec(pr[:, :, 7:16])[rule]; d1 = dec(pr[:, :, 0:3])[rule]
            r[f'SqL3_{rule}'] = sc(ec[sq]-1, d3[sq], np.ones(len(sq), bool))
            r[f'ExtL3_{rule}'] = sc(ec[gt]-1, d3[gt], np.ones(len(gt), bool))
            r[f'L3_{rule}'] = sc(ec[wr]-1, d3[wr], np.ones(len(wr), bool))
            r[f'L2_{rule}'] = sc(wrong[te].astype(int), d2[te], np.ones(len(te), bool))
            p9w = pr[:, :, 7:16]
            if rule == 'mean':
                pc = p9w.mean(1)[:, [0, 3, 6]].sum(1)
            else:
                wsel = p9w.max(2).argmax(1)
                pc = p9w[np.arange(len(labels)), wsel][:, [0, 3, 6]].sum(1)
            r[f'L2flat_{rule}'] = sc(wrong[te].astype(int), (pc[te] < 0.5).astype(int), np.ones(len(te), bool))
            r[f'L1_{rule}'] = float((d1[te] == ex[te]).mean())
            r[f'SqL3inner_{rule}'] = sc(ec[ivs]-1, d3[ivs], np.ones(len(ivs), bool))
        r['picked'] = 'maxconf' if r['SqL3inner_maxconf'] > r['SqL3inner_mean'] else 'mean'
        r['SqL3_innerchosen'] = r[f'SqL3_{r["picked"]}']
        rows2.append(r)
with open(OUT / 'aggregation_rules.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows2[0].keys())); w.writeheader(); w.writerows(rows2)

def ms(v):
    v = [x for x in v if x == x]
    return (round(100*float(np.mean(v)), 2), round(100*float(np.std(v, ddof=1)), 2)) if v else (None, None)
print('arm'.ljust(18), 'folds', 'SqL3 mean->maxconf', 'd', 'ExtL3', 'L2', 'L2flat', 'L1', 'inner-chosen')
for arm in NPZ:
    rs = [r for r in rows2 if r['arm'] == arm]
    if not rs: continue
    d = [r['SqL3_maxconf'] - r['SqL3_mean'] for r in rs]
    print(arm.ljust(18), len(rs),
          ms([r['SqL3_mean'] for r in rs]), '->', ms([r['SqL3_maxconf'] for r in rs]),
          (round(100*np.mean(d), 2), round(100*np.std(d, ddof=1), 2) if len(d) > 1 else None, sum(x > 0 for x in d)),
          ms([r['ExtL3_mean'] for r in rs]), '->', ms([r['ExtL3_maxconf'] for r in rs]),
          ms([r['L2_mean'] for r in rs]), ms([r['L2flat_mean'] for r in rs]),
          ms([r['SqL3_innerchosen'] for r in rs]))
print()
print('per-fold emu vs modea (Squat L3, archived rule):')
e = {r['fold']: r['SqL3'] for r in rows if r['arm'] == 'emu_128_imu_aux'}
m = {r['fold']: r['SqL3'] for r in rows if r['arm'] == 'modea_128_imu'}
print([round(100*(e[f]-m[f]), 1) for f in sorted(e)], 'mean', round(100*np.mean([e[f]-m[f] for f in e]), 2))
