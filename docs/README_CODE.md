# Code behind the calibration tables and figures

Four scripts, in the order they run.

`extract_from_infer_npz.py` - runs on the machine that holds the port's per-window predictions
(`/home/ubuntu/port/infer_f<fold>_<arm>.npz`), with the project venv. Reads only, trains nothing.
Prints one line per arm, fold and level with n, ECE, Brier and selective accuracy at five coverage
levels, then the ten reliability bins for L2, per-participant test accuracy, the three confusion
matrices with counts, and the 25-epoch inner-validation curves.

`fig_data.py` - the transcribed record of what the step above printed: confusion counts, per-participant
accuracies, and per-fold ECE, Brier and reliability bins. This file is the manual link in the chain;
the raw predictions are 70 MB and are not in the package, so the numbers live here.

`cal_export.py` - writes `calibration_per_fold.csv`, `calibration_means.json`,
`reliability_bins_L2.csv`, `confusion_counts.csv` and `participant_accuracy.csv` from `fig_data.py`.
Every mean is computed from the per-fold rows rather than typed.

`neural_calibration_make_figs.py` - draws the four figures from the same source at 300 dpi.

Run `cal_export.py` then `neural_calibration_make_figs.py` from a directory that contains `fig_data.py`, with numpy and
matplotlib available. Nothing here touches the model, the data or the splits.

The definitions the tables depend on, which are not negotiable across reruns: trial-level
probabilities are the mean of a trial's four window distributions; confidence is the maximum class
probability of that level's own head; L3 is scored on ground-truth wrong trials only; ECE is
equal-width with ten bins and fixed edges, not adaptive; Brier is multiclass for L1 and binary for
L2 and L3; selective prediction rejects lowest confidence first.
