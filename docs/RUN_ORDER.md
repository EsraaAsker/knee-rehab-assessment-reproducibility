# Her model on KneE-PAD: exact run order

This package is the implementation that produced the fold-0 reference numbers in section 7.
It is a streaming port of `train_hierarchical_conditional_l3.py`: same windowing, same network,
same loss, same optimiser and schedule, same checkpoint-selection rule. The only deliberate
deviations are the split (our subject-independent folds instead of her subject-dependent split)
and the extra reporting of our own decision rule alongside hers.

Run section 3 (parity) before spending anything on training.

## Files

| file | what it does |
|---|---|
| `prep.py` | builds the per-subject window caches from the raw arrays (fold-independent, run once) |
| `port2.py` | `pack` = memmap builder, `stats` = train-only normalisation for one fold, `train` = 25 epochs, resumable |
| `eval_port.py` | `infer` = window predictions + embeddings, `metrics` = trial-level numbers and the participant probe |
| `parity.py` | data-path parity against her original in-memory path, no training |
| `splits/` | `subject_independent_fold0..4.json`, the five leave-subjects-out folds |
| `CONFIGS.md` | the three configurations and exactly what changes between them |
| `requirements.txt` | pinned versions from the reference box |

## 0. Environment

Python 3.10, CPU only, no GPU needed and none used.

```
pip install -r requirements.txt
export PORT_RAW=/data/dataset      # contains Subject_1 .. Subject_31
export PORT_WORK=/data/port        # needs ~22 GB free
export PORT_SPLITS=$(pwd)/splits
export PORT_FOLD=0
export OMP_NUM_THREADS=1           # the code pins torch to one thread; keep it for comparability
```

## 1. Dataset (must be fetched on the other machine)

KneE-PAD, Zenodo record 12112951, file `dataset.zip`, 289,422,480 bytes,
md5 `7fb619392dd7cb5cf46ed30a8d94f224`, CC BY 4.0.

Unzip so that `$PORT_RAW/Subject_<n>/<label 0-8>/Trial_<m>/{imu.npy,emg.npy}` exists.
31 subjects, 2,086 trials in the archive. Two have zero-length EMG arrays
(`Subject_18/6/Trial_1`, `Subject_27/6/Trial_1`); the loader drops them, which is why the splits
hold 2,084 trials. Do not repair or replace them.

## 2. Build the window caches, once, before any fold

```
python3 prep.py
python3 port2.py pack --which base
python3 port2.py pack --which loo
```

- `prep.py` reads 289 MB of raw npy and writes ~3.8 GB of per-subject npz into `$PORT_WORK`.
  Measured CPU cost on the reference box: 30 ms per trial, so about 1 minute for 2,084 trials;
  the rest is disk. Resumable: existing subject files are skipped.
- `pack` copies those caches into float32 memmaps under `$PORT_WORK/pack`: 3.8 GB read, 9.2 GB
  written per variant. Not timed on the reference box; budget a few minutes each on a normal disk.
- Total disk: caches 3.8 GB + base pack 9.2 GB + loo pack 9.2 GB, about 22 GB.

Nothing in section 2 depends on the fold, so it is done once for all fifteen runs.

## 3. Parity gate (seconds, no training). Do this first.

```
export PORT_FOLD=0
python3 parity.py
```

Expected output shape:

```
reference batch: 64 windows from 16 fold-0 training trials
max |IMU diff| 1.4e-06   max |EMG diff| 7.6e-06   (input scale ~1 after normalisation)
max |logit diff| across the four heads: 2.0e-06
argmax agreement per head (L1, L2, L3, flat9): [True, True, True, True]
```

It compares her original in-memory path (her `windows()` copied verbatim, train-only normalisation,
her `avg_pool1d` reductions) against this package's streaming path on the same 64 windows, then
pushes both through the same network. Without a trained checkpoint it uses a fresh seed-1
initialisation, which is correct: parity is a property of the data path, not of the weights.

If any difference is above ~1e-04 or any argmax disagrees, stop and report it. Do not train.

## 4. The per-fold run (the unit of cost)

For each fold `F` in 0..4 and each configuration `C` in `base`, `loo`, `w16`:

```
export PORT_FOLD=F
python3 port2.py stats --which base        # once per fold; used by base and w16
python3 port2.py stats --which loo         # once per fold; only if you will run loo
python3 port2.py train --config C --minutes 90
python3 eval_port.py infer --config C --minutes 15
python3 eval_port.py metrics --config C
```

Rules that matter:

- `stats` must be recomputed for every fold. It writes `pack/stats_f<F>_<which>.npz`, fitted on
  that fold's TRAIN trials only. Reusing another fold's file is test-set leakage.
- `train` is resumable and checkpoints every epoch (`ck2_f<F>_<C>.pt`). If a call is interrupted,
  run the identical command again and it continues from the next epoch. It stops at 25 epochs and
  prints `train step finished`.
- `infer` is resumable too (`infer_f<F>_<C>.npz` carries a `done` counter) and `metrics` refuses to
  run until all 8,336 windows are done.
- `--minutes` is a per-call time budget only. It never changes the training protocol: the schedule
  is cosine over a fixed 25 epochs.
- Keep `PORT_FOLD` set in the same shell for all four commands of a run.

## 5. What to send back

Per fold and configuration:

- `$PORT_WORK/eval_f<F>_<C>.json` - the numbers (the deliverable)
- `$PORT_WORK/log2_f<F>_<C>.json` - per-epoch inner-validation flat macro-F1
- `$PORT_WORK/parity_f0.json` - the parity gate result for fold 0

Do not send checkpoints, memmaps or the npz caches.

## 6. Cost, measured on the reference box (1 vCPU, 1 GB RAM)

| step | measured |
|---|---|
| one training epoch | 105-111 s (260 steps, batch 32) |
| 25 epochs = one fold of one configuration | 44-46 min |
| inference, 8,336 windows | 41 s |
| metrics (includes the 31-class probe) | 4 s |
| `stats` for one fold | ~3 s warm page cache, disk-bound cold |
| `prep.py`, once | ~1 min CPU plus write time |
| `pack`, once per variant | not timed: 3.8 GB read, 9.2 GB write |

So one fold of one configuration is about 45-50 minutes of compute, and 14 runs (four anchor folds
plus two configurations across five folds) is about 11 hours of compute before prep. At the measured
rate of about 80 credits per compute-hour that is roughly 900-1,000 credits, inside the ~1,200 budget.

## 7. Fold-0 reference values

Protocol label for every number: subject-independent fold 0, 1,314 train / 350 inner-val / 420 test
trials, 6 held-out test subjects, single seed, 25 epochs, checkpoint selected by HER rule (inner-val
flat 9-way macro-F1) which is epoch 12, predictions are the trial-level mean of the four window
distributions.

| quantity | rule | fold-0 value |
|---|---|---|
| L1 exercise recognition | argmax of her 3-way head | 0.9976 |
| L2 balanced accuracy | HER rule: argmax of the 2-class Correct/Wrong head | 0.7242 |
| L2 balanced accuracy | OUR rule: flat 9-way head collapsed to p_correct, threshold 0.5 | 0.6787 |
| recall Correct / Error-1 / Error-2 | from her 2-class head | 0.598 / 0.867 / 0.836 |
| L3 error type, truly-wrong trials | her L3 head argmax | 0.6902 (n=241) |
| Squat L3 | same, squat trials only | 0.4991 (n=104) |
| Extension L3 | same, extension trials only | 0.8472 (n=126) |
| participant probe on the 128-d pooled embedding | standardise, PCA-50, logistic, 31 classes, 5-fold | 0.856 (chance 0.032) |

`metrics` also prints `L2_check_mean_of_recalls`, which must equal `L2`; if it does not, the labels
and the decision rule have been crossed somewhere.

A retrain on different hardware is not bit-identical: BLAS kernels and thread ordering differ, so a
25-epoch run can drift by a point or two. The exact gate is section 3 (parity, ~1e-06). The table
above is a character check: fold-0 `base` should land L2 0.6787 (our rule) / 0.7242 (her rule)
within about +/-2 points, L1 at 0.99, Squat L3 near 0.50, probe high. A fold-0 result far outside
that means the package was not run as specified, and the folds 1-4 numbers would not be the same
experiment.
