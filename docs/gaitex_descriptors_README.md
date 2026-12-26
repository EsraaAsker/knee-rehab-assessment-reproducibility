# Shared descriptor + evaluation module

One implementation of the per-window descriptors and of the participant-disjoint
ExtraTrees protocol, so every dataset in the comparison table is scored by the same code.

Files
- `gaitex_descriptors.py` - the module and CLI. Pure Python + numpy; sklearn only for `eval`.
- `../gaitex_descriptors_rd.csv` - GAITEX rd descriptor matrix, one row per window
  (760 rows): `window_id, subject, exercise, label, rep, fold, n_samples, duration_s`,
  then 227 descriptor columns.

Verified: run on one GAITEX trial, the module reproduces the shipped GAITEX matrix
bit-for-bit (229 columns, max absolute difference 0.0 against the matrix produced
during the GAITEX run).

## Descriptor definition

Per window, per sensor, quaternion channels only:
- orientation of the sensor relative to its own orientation at the first sample of the
  window, as a rotation vector (axis x angle): mean, sd, min, max, range of each of the
  three components (15 per sensor)
- angular speed |dq|/dt: mean, sd, max, p90 (4 per sensor)
- per sensor pair: relative-angle series mean, sd, min, max, range, plus the rate of
  change of the relative angle: mean, sd, max (8 per pair)
- window sample count and duration (2, shared)

No resampling, no padding, no filtering, no smoothing, no gap filling, no channel
selection, no feature scaling. Window length is carried as a feature, not normalised away.
The only transformation is the per-window first-sample relative orientation, which removes
the constant mounting offset per trial and is the analogue of per-subject centring.

## Usage

Extract descriptors from one wide IMU CSV plus a window file:

    python gaitex_descriptors.py extract \
        --imu xsens_imu_data_segment_registered_austra_rd.csv \
        --windows timestamps_austra_rd.csv \
        --out austra_rd_features.csv --subject austra --exercise rd

The window file needs `label`, `temporal_segment_start_[s]`, `temporal_segment_end_[s]`
columns (GAITEX layout). The IMU file needs a time column first and sensor quaternion
columns named `<sensor>_QX/_QY/_QZ/_QW`; sensor groups are detected from the header, so
prefixed names work, and pairs resolve by suffix (`XSens_LowerLeg_Right` ->
`LowerLeg_Right`). Other datasets pass their own pairs:

    --pairs "LowerLeg_Right:Foot_Right,UpperLeg_Right:LowerLeg_Right"

Evaluate a descriptor matrix (leave-one-subject-out, ExtraTrees 500 trees):

    python gaitex_descriptors.py eval --features gaitex_descriptors_rd.csv --task l2
    python gaitex_descriptors.py eval --features ... --task flat4
    python gaitex_descriptors.py eval --features ... --task l3
    python gaitex_descriptors.py eval --features ... --task pair --pair supination,pronation
    add --zscore for the per-subject normalised arm, --trees N to change the forest size.

`eval` prints per-task mean and sd of balanced accuracy across folds and writes per-fold
values to `--out`. Tasks: `l2` = correct vs error (2 classes), `flat4` = every label as its
own class, `l3` = error type given error, `pair` = one binary error-type contrast.

## Normalisation arms

- `base`: descriptors as computed, no per-subject statistics. Nothing from the test
  subject is used.
- `--zscore`: each feature standardised per subject using all of that subject's windows,
  labels never used. This needs the test subject's own unlabelled windows, so it is a
  calibration-set setting, not label-free cross-subject generalisation. It is the arm that
  corresponds to the loo setting in the KneE-PAD work.

## Reproducing the GAITEX numbers

    python gaitex_descriptors.py eval --features /downloads/gaitex/gaitex_descriptors_rd.csv --task l2
    python gaitex_descriptors.py eval --features /downloads/gaitex/gaitex_descriptors_rd.csv --task l2 --zscore

Same estimator, same hyperparameters, same folds for every dataset. Only the descriptor
set differs between datasets whose channels are not quaternions (PHYTMO carries linear
acceleration, turn rate and magnetic field), and that difference must be stated in the
table caption rather than hidden.
