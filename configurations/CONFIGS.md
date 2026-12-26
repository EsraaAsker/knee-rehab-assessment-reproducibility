# The three configurations

All three share: the same network (`MS(c=48,d=32)` and `MS(c=8,d=32)` with kernels 3/7/15, concat 128,
2 TransformerEncoderLayers d=128 nhead=4 ff=256 dropout 0.1 norm_first, attention pooling, four heads
of 3/2/2/9), the same 4-window / 50%-overlap / 593-IMU / 5,037-EMG windowing, `avg_pool1d(3,3)` and
`(8,8)` input reduction, the same weighted cross-entropy with 0.05 label smoothing, AdamW at 2e-4 with
weight decay 1e-4, cosine over 25 epochs, batch 32, seed 1, train-only per-channel normalisation, and
the same checkpoint-selection rule (inner-validation flat 9-way macro-F1). Same folds, same
evaluation code, same reporting rules.

## 1. `base` - the anchor

Her architecture exactly as published, width 128 at the bottleneck, all eight sensor units, raw
windows. This is the configuration that produced the fold-0 anchor (L2 0.7242 her rule, 0.6787 ours).

Use: the paper's headline model. Fold 0 is done; folds 1-4 complete its five-fold row.

## 2. `loo` - subject-relative inputs

Identical network, loss, schedule, selection and folds. The only change is the input tensor: each
trial's IMU and EMG channels are z-scored using that subject's OTHER trials (leave-one-trial-out)
before windowing, which removes the subject's absolute amplitude and level. It reads the
`imu_loo` / `emg_loo` slice of the same caches and gets its own per-fold normalisation file
(`stats_f<F>_loo.npz`).

Use: in the descriptor programme this space was both the most subject-invariant representation
(participant probe 0.053 against 0.569 for the width-64 arm) and the best L2 (0.7596 five-fold).
It is the arm that tests whether that advantage survives inside her architecture, and it is the
paper's strongest single claim if it does.

## 3. `w16` - capacity reduction

Identical to `base` except that the pooled 128-d vector is projected to 16 dimensions before the
four heads (`nn.Linear(128, 16)` in place of identity). Everything else is unchanged, and it reuses
the `base` pack and the `base` normalisation file.

Use: the cheapest capacity ablation, and the one that separates "the model is good" from "the model
is big". In the descriptor programme the width curve was flat on accuracy between width 16 and 128
while the participant probe fell monotonically from 0.909 at width 128 to 0.136 at width 8, so this
arm is where an accuracy-versus-invariance trade-off would show up.

## Deliberately not in this tranche

`few-shot k=5` and the DANN line. Both change the training loop rather than the inputs or the
capacity, so neither is covered by the parity gate on this code. They belong in a second tranche
after folds 1-4 of the three above are in hand, and they need their own parity check first.
