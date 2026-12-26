# Calibration and figure source data, KneE-PAD neural grid

Every number here comes from the port's saved per-window predictions (`infer_f<fold>_<arm>.npz` on the
run box) reduced to trial level. No model was retrained to produce any of it, and nothing was tuned.

## Protocol these numbers describe

Participant-disjoint five-fold split, `StratifiedGroupKFold(5, shuffle=True, random_state=42)` grouped
on subject and stratified on the nine-class label, with no subject in more than one of train,
inner-validation and test. Trial-level probabilities are the mean of a trial's four window
distributions. Test trials of the fold only. Per-fold test sizes: 420, 425, 432, 380, 427.

Arms: `base` is the model as specified with the full IMU input, `loo` is the same model with
per-subject leave-one-out z-scored inputs, `w16` is the same model with a 16-wide bottleneck instead
of 128. `w16` has only folds 0 and 1 in this export, because the other three folds had not been run
when it was written. Nothing is extrapolated to fill them.

## Files

`calibration_per_fold.csv` - one row per arm, fold and level: n, ECE, Brier, and selective accuracy at
coverage 0.5, 0.7, 0.8, 0.9 and 1.0.

`calibration_means.json` - unweighted mean ECE and Brier per arm and level, over the folds that exist.
Per-fold values are the primary record; these means are a summary, not a substitute.

`reliability_bins_L2.csv` - the ten equal-width bins behind the reliability diagram, for the L2 head,
per arm and fold: bin bounds, n in the bin, mean confidence, empirical accuracy. Bins 0 to 4 are
listed with n = 0 because they are empty in every fold: this model never assigns a trial a confidence
below 0.5.

`confusion_counts.csv` - trial-level confusion counts at L1 (3x3), L2 (2x2) and L3 (2x2, truly-wrong
trials only) per arm and fold, as true class, predicted class, count.

`participant_accuracy.csv` - per held-out participant per fold per arm: number of test trials and flat
nine-class trial accuracy. This is the data behind the per-participant figure.

## Definitions, stated so the numbers are reproducible and comparable

Confidence is the maximum class probability of that level's own head, at trial level. L3 is scored on
ground-truth wrong trials only, which is why its n is smaller than the fold's test size.

ECE is the standard equal-width form: ten bins with fixed edges at every tenth of the unit interval,
bin weight n_bin over n, ECE = sum over bins of (n_bin/n) * |accuracy_bin - confidence_bin|. This is
not an adaptive-bin ECE, and the two are not comparable. Because five of the ten bins are always
empty, the equal-width value is not a monotone transform of what an adaptive-bin ECE would give.

Brier is the multiclass Brier score for L1 (sum of squared differences over the three classes) and the
binary Brier score for L2 and L3.

Selective prediction rejects lowest-confidence trials first and reports accuracy on the retained set
at the stated coverage.

## What the numbers say, in one paragraph

The L2 miscalibration is concentrated in the top bin, which holds roughly half of every fold's trials
at a mean confidence near 0.96 with empirical accuracy between 0.81 and 0.90. A single temperature
above 1 would remove most of the ECE, and because temperature scaling is monotone it cannot reorder
trials, which is why selective accuracy at 90 percent coverage sits within about a point of full
coverage in every fold. Calibration is improvable; selective prediction is unchanged.

## Provenance

Computed on the Manus run box from `/home/ubuntu/port/infer_f*_{base,loo,w16}.npz` on 14 December 2026,
then transcribed into these files. The transcription was checked against the run's printed output and
the per-fold confusion counts were checked against the eval JSONs: base fold 0 L2 balanced accuracy
recomputes to 0.7319 from `confusion_counts.csv`, matching `eval_f0_base.json`.

## Figures

Four figures are drawn from these tables and live in `06_Figures` of this package:
`neural_fig1_confusion_folds01.png` (trial-level confusion matrices at L1, L2 and L3 for the three arms on
folds 0 and 1, counts shown), `neural_fig2_participant_accuracy.png` (per-participant test accuracy, which is
what `participant_accuracy.csv` holds), `neural_fig3_reliability_L2.png` (the bins in
`reliability_bins_L2.csv`, folds 0 and 1), `neural_fig4_calibration_heatmap.png` (ECE and Brier by arm and
fold, with w16's unrun folds marked rather than filled), `neural_fig5_learning_curves.png` (the 25-epoch
inner-validation curve per fold with the selected checkpoint circled), `neural_fig6_probe.png` (subject
identity probe per fold and arm, with the 1/31 chance level drawn), and `neural_fig7_perfold_metrics.png`
(L2 and L3 balanced accuracy by arm and fold).

## Regenerating this from the predictions

Three steps, and only the first needs the machine that holds the prediction files.

1. On the run box, with the project venv: `extract_from_infer_npz.py` prints the calibration lines,
   reliability bins, per-participant accuracies, confusion counts and inner-validation curves. It
   reads `infer_f<fold>_<arm>.npz` and the split files, and trains nothing.
2. Those printed values are carried in `fig_data.py` as the transcribed record, because the raw
   prediction files are about 70 MB and are not in this package. They live at
   `/home/ubuntu/port/infer_f<fold>_<arm>.npz` on the Manus run box, four windows per trial, sixteen
   probability columns in the order L1 3, L2 2, L3 2, flat 9, plus the embedding.
3. `cal_export.py` writes the CSV and JSON files here from `fig_data.py`; `neural_calibration_make_figs.py` draws the
   figures from the same source.

The transcription in step 2 is the only manual link in the chain. Every mean in
`calibration_means.json` is computed from the per-fold rows rather than typed, and the confusion
counts were checked against the eval JSONs as described under Provenance.

## Regenerating the tables from the predictions directly

Once the prediction files are in this folder (or anywhere readable), the tables are produced by one
command and nothing is transcribed by hand:

    python npz_export.py --work /path/to/port --splits /path/to/cv/splits --out ./tables

`--work` is the directory holding `infer_f<fold>_<arm>.npz` together with `labels_<which>.npy` and
`tids_<which>.npy` in its `pack/` subdirectory, which is `/home/ubuntu/port` on the Manus run box.
`--splits` holds `subject_independent_fold<F>.json`. It writes the same five files that are in this
folder, with the same columns, and trains nothing.

Status: `npz_export.py` is written and tested end to end against synthetic prediction files of the
same shape and schema, but the real prediction files are not in this package yet, so the CSVs here
were produced by `cal_export.py` from the transcription in `fig_data.py`. When the predictions land,
run `npz_export.py` and diff its output against these files; if any value moves, the transcription was
wrong and these tables are the ones to replace.

## Verification against a direct read of the predictions (14 December 2026)

The predictions are not in this package, so the tables were checked the other way round: a script on
the run box recomputed `calibration_per_fold.csv` from the `infer_f<fold>_<arm>.npz` files and printed
it, and that output was diffed against the file here. Result: identical, 37 of 37 lines, every value
matching to the four decimal places in the table. The only difference in the raw bytes was the line
terminator, CRLF from the CSV writer here against LF from the printout, which is not a difference in
content.

SHA-256 of each prediction file that was read, so a future regeneration can be shown to use the same
input:

| arm | fold | sha256 of infer_f<fold>_<arm>.npz |
|---|---|---|
| base | 0 | c80658d1a03b44c041a594975663e89c12905919caaed47d1abe397ce52a01ef |
| base | 1 | fd9fcd99bddce2ca72012805cfe60b12b07d7689725f6bcaf422e0ab9604f86b |
| base | 2 | 2feb5fdc0b0bd928b2b8538526e830dfef64c1893815d5f33940054103d388b3 |
| base | 3 | 9a00e6c048d1d3e9d1f48c465a637f2ee50d83c43024c3a84f1aad7405aea961 |
| base | 4 | b3c2f51ff0291f8064df9ade65d908542b6d17f02a561ef46f6f6d7564172cac |
| loo | 0 | 316e132f3cb883c9a6cb5652d79d88074893b1ce93cd26bab5be1dc5bd34ae01 |
| loo | 1 | fafd1637c72b433c46ba76b4bf37eedd5bbe1a23ef37a0a7ce7c462181adcecb |
| loo | 2 | c1380572593bc7fd5d92b8e3997f055c41629b9112ea0ed8db96024309c0504e |
| loo | 3 | f9939b4dfb1c200490022c7bcfc99330c30926df6417bef580f77031b695ec5e |
| loo | 4 | d6bb8c70c54761167cd7e00b17c3f851f33a0988298d5f333a67f298652831ba |
| w16 | 0 | aeb1a3199c060448ebeb228697dc836dba6dd087e0898a3a00156a44dba46a37 |
| w16 | 1 | ee5ae656f3d8edfa592524734a4221b2cdd78cd58b157d40c53f41c8f0c30680 |

What this does and does not establish. It establishes that every number in `calibration_per_fold.csv`
is what a direct read of the predictions produces, so the table in the paper is not resting on a hand
transcription. It does not make the folder able to regenerate the table without the predictions; for
that the npz files would have to be present, and `npz_export.py` is ready for them.

The same direct read also produced the reliability bins, the confusion counts and the per-participant
accuracies that the other three CSVs and the four figures are built from, from the same files.
