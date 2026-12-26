# Mode A (IMU-only) path for the streaming port

Adds the no-EMG branch to `port2.py` and a `modea` config to `eval_port.py`, so the port can express
her mode A exactly. Three edits, in `MODEA_PATCH.diff`.

## What changed

1. `port2.py`, env block: `NO_EMG = os.environ.get('PORT_NO_EMG', '0') == '1'`, the default for the
   new flag.
2. `port2.py`, `Net.__init__`: takes `use_emg=None`; when it is None it resolves from `NO_EMG`. It
   stores `self.use` (the same attribute name her model uses) and builds
   `nn.Linear(128 if use_emg else 64, 128)` for the projection.
3. `port2.py`, `Net.forward`: when `self.use` is False the EMG branch is skipped and `z = u`, the IMU
   encoder output, exactly as in her `forward`. Everything after the projection is untouched.
4. `port2.py`, `train()`: `Net(width, use_emg=(args.config != 'modea'))`.
5. `eval_port.py`: `CFG['modea'] = 128`, and `load()` passes `use_emg=(cfg != 'modea')`.

Nothing else in the package changed. `DS` still returns both tensors; the EMG tensor is simply not
consumed, which is what her own `DS` does in mode A.

## Verification, done locally on torch 2.14.1 with no Manus credits

Her `MS` and `Net` classes were extracted verbatim from `train_hierarchical_conditional_l3.py` and
executed, so the reference is her code, not a transcription of it. Weights were shared between her
model and the port by state dict, on one random batch of 6 windows (IMU 48x197, EMG 8x629, the shapes
that exist after the documented `avg_pool1d` reduction).

| comparison | max abs logit diff | argmax agreement (L1, L2, L3, flat9) |
|---|---:|---|
| patched port (EMG on) vs pristine port | 0.000e+00 | all four agree |
| patched port (EMG on) vs her `Net(True)` | 0.000e+00 | all four agree |
| patched port (EMG off) vs her `Net(False)` | 0.000e+00 | all four agree |

Parameter counts match her model exactly in both configurations: 392,849 with EMG, 384,657 without.
The difference, 8,192, is exactly the projection matrix and bias that disappear when the input is
64 wide instead of 128. State-dict keys are identical, so her checkpoints load into the port without
renaming. `PORT_NO_EMG` unset gives `use=True, proj.in_features=128`; `PORT_NO_EMG=1` gives
`use=False, proj.in_features=64`.

The important one is the first row: the existing configs, base and loo and w16 and w64, still take the
original path bit for bit, so the five-fold grid results already computed are untouched by this patch.

## Running mode A

```
S=/path/to/splits ; PY=python   # the venv with torch, sklearn, scipy
PORT_FOLD=0 PORT_WORK=$WORK PORT_SPLITS=$S $PY port2.py stats --which base
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PORT_THREADS=6 PORT_FOLD=0 PORT_WORK=$WORK PORT_SPLITS=$S \
  $PY threads_run.py train --config modea --minutes 90
PORT_FOLD=0 PORT_WORK=$WORK PORT_SPLITS=$S $PY eval_port.py infer --config modea --minutes 15
PORT_FOLD=0 PORT_WORK=$WORK PORT_SPLITS=$S $PY eval_port.py metrics --config modea
```

`stats --which base` is the same per-fold, train-only IMU statistics the base arm uses; mode A needs
no EMG statistics and the ones computed are simply unused. Checkpoints and result files are named
`*_modea`, so they cannot collide with base, loo or w16.

Unlike w16, mode A needs no metrics wrapper: the embedding is 128 wide after the projection, so the
probe's `PCA(n_components=50)` is valid and the probe is directly comparable to base and loo.

## Caveat for the paper

This patch makes the port able to run mode A. It does not make the existing subject-dependent mode A
result into a participant-disjoint one. Those five folds are a new experiment.
