# Knee-rehabilitation movement-quality assessment: code and configurations

Code, configurations and fold splits for the manuscript on wearable knee-rehabilitation assessment
(three cohorts: KneE-PAD, PHYTMO, GAITEX, plus the 48-channel retrain). The code is public; the paper is under submission.

**The outputs are not here.** Per-fold metrics, per-trial and per-window predictions, logs, checkpoints,
figures, the datasets and their description, the manuscript and the NUMBER_MAP that goes from a printed
number to its file all live in the reviewer folder on Google Drive:

https://drive.google.com/drive/folders/1RbkhGvmCtG1I7Argh77ugsWcQ-LYDwOb

Its top-level README says what reproduces and what does not; this one says which script and which
configuration produce which experiment.

## Layout

| folder | contents |
|---|---|
| `preprocessing/` | window packing, resampling, the leave-one-trial-out z-scored copies, the cache builders, the descriptor extraction for KneE-PAD and GAITEX |
| `training/` | the network (`port4.py`), the descriptor training and sweeps, the CM-SICNet training, the PHYTMO port |
| `evaluation/` | scoring, prediction export, the table builders, the split-half scorer, the fusion and blend diagnostics |
| `models/` | the model definition, the Mode A patch (EMG branch dropped), the shipped-versus-patched port copies |
| `figures/` | the figure scripts that are not experiment-specific |
| `configurations/` | `CONFIGS.md`, `requirements.txt`, the run configuration JSONs, and `folds/` with the five participant-disjoint split files |
| `experiments/` | per-experiment scripts and drivers for the arms whose code is specific to them (XAI, GAITEX derived channel, accuracy-from-XAI, PHYTMO optical, CM-SICNet, Table 8, the corrected port reruns) |

Every script carries a header: what it does, what it reads, what it writes, the environment variables it
takes, and how to invoke it. The headers were derived from the code itself (module docstring, argument parser,
file opens, environment reads), so they describe what the file does rather than what it was meant to do.

## Environment

Python 3.10, torch 2.14.1+cpu (CPU only, no GPU), numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, 1 vCPU,
Linux. The library versions of the environment that produced the manuscript's neural numbers were not
recorded before that container was replaced; the consequences are stated in the Drive README and in the
paper's reproducibility section.

## Order to run

1. **Data.** KneE-PAD from Zenodo, doi 10.5281/zenodo.12112951 (CC BY 4.0), unpacked to a `dataset/` directory.
   Two archive trials are empty and excluded everywhere: `Subject_18` class 6 trial 1 and `Subject_27` class 6
   trial 1.
2. **Pack.** `preprocessing/prep.py` with `PORT_RAW`, `PORT_SPLITS`, `PORT_WORK`: four windows at 50 percent
   overlap, resampled to 593 IMU and 5,037 EMG samples, with the leave-one-trial-out z-scored copies built in
   the same pass. Then `training/port2.py pack --which base` and `--which loo`.
3. **Train.** `training/port4.py` from those memmaps; checkpoint selection is inner-validation L2 balanced
   accuracy, earliest epoch on ties.
4. **Score.** `evaluation/eval_port4.py` for L2, L3, SqL3, ExtL3, L1 and the identity probe;
   `evaluation/export_preds4.py` for the per-window and per-trial CSVs.
5. **Reduce.** `evaluation/newrule_table.py`, `ensemble4.py`, `agg_windows4.py`, `fusion804.py`, `blend804.py`,
   `diag_fusion.py`, `repro804.py`, `repro804_pertask.py`, `probe_paths.py`.
6. **Descriptor arms.** `evaluation/repro804_pertask.py --features features_trial.csv --splits configurations/folds/`.
   This is the pipeline that reproduces to four decimals across environments.

## Experiment to script and configuration

Fold splits for every fold-based experiment are `configurations/folds/subject_independent_fold0-4.json`.
`configurations/CONFIGS.md` gives the arm definitions and `configurations/requirements.txt` the environment.

| experiment | what it is | script | configuration |
|---|---|---|---|
| 01 neural grid, KneE-PAD | base, loo, w16, Mode A, base fold-0 rerun | `training/port4.py`, `evaluation/eval_port4.py`, `evaluation/export_preds4.py` | `CONFIGS.md` arms base / loo / w16 / modea; `configurations/folds/` |
| 02 descriptor arms, KneE-PAD | ExtraTrees over 804 descriptors, IMU-only arm | `evaluation/repro804_pertask.py`, `preprocessing/gaitex_descriptors.py` | 500 trees, seed 0, `configurations/repro804_pertask_splits.json` |
| 03 subject-dependent ablation | rows A to F | `experiments/experiment_03/` | one fixed 70/30 split |
| 04 trial-level CV | trial-stratified against subject GroupKFold | `experiments/experiment_04/` | 5 folds x 3 seeds |
| 05 squat binary block | exact binary baseline, nested sensor pairs, representations | `experiments/experiment_05/` | 5 outer folds |
| 06 CM-SICNet | November deliverable, nine ablations | `experiments/experiment_06/train.py`, `models.py` | `experiments/experiment_06/config.json` |
| 07 AIOT common folds | ten folds, twelve models | `experiments/experiment_07/` | `CONFIGS.md` |
| 08 PHYTMO ported network | port, seeded rebuild, sensor sweep | `training/port4.py`, `training/sweep_c01.py`, `experiments/experiment_08/` | `experiments/experiment_08/` |
| 09 PHYTMO optical vs inertial | agreement study | `experiments/experiment_09/` | `experiments/experiment_09/` |
| 10 GAITEX descriptor arms | rd, rgs, per-subject z, seeds, sensor subsets | `preprocessing/gaitex_descriptors.py`, `preprocessing/gaitex_extract_per_sensor_blocks.py`, `experiments/experiment_10/` | LOSO folds, ExtraTrees 500, seed 0 |
| 11 GAITEX derived channel | neural arm on derived channels | `experiments/experiment_11/derive_cache.py`, `train_gaitex.py`, `descriptor_arm.py` | `experiments/experiment_11/` |
| 12 XAI level 3 | window attribution, identity probe, aggregation | `experiments/experiment_12/` (`core.py`, `part2.py`, `part3.py`, `figs.py`) | reads the archived prediction CSVs |
| 13 XAI error type | conditional binary readout, permutation tests | `experiments/experiment_13/` (`attrib.py`, `perm.py`, `stats.py`, `figs.py`) | reads the archived embeddings |
| 14 accuracy from XAI | most-confident-window aggregation | `experiments/experiment_14/` (`exp1_offline.py`, `exp2_offline.py`, `train1.py`) | `experiments/experiment_14/` |
| 15 cross-cohort relation | 98-fold gain relation, regression to the mean | `evaluation/analyse_merged.py`, `analyse_persubject.py`, `experiments/experiment_15/` | `experiments/experiment_15/splits_*.json` |
| 16 width control | width 128 against 256, same container | `training/port4.py` with `PORT4_PACK` and the width config | `CONFIGS.md` width arms |
| 17 multi-seed and selection rule | seeds 1 to 3, old and new checkpoint rule | `training/port4.py`, `evaluation/newrule_table.py`, `ensemble4.py` | `CONFIGS.md`; `configurations/folds/` |
| 18 time warping | augmentation arm | `training/port4.py` with `PORT_TW` set | `CONFIGS.md` |
| 19 descriptor reproduction and fusion | 804 reproduction, embeddings, fusion and blend | `evaluation/repro804_pertask.py`, `fusion804.py`, `blend804.py`, `matched804.py` | `configurations/repro804*.json`, `blend804_rows*.json` |
| 20 corrected port reruns | corrected scaling, Mode A retrained | `experiments/experiment_20_corrected_port_reruns/port4.py`, `run_train_fixed.sh` | that folder |
| 21 48-channel retrain | the paper's fourth cohort, base and loo | `training/port4.py`, `evaluation/split_half_knee.py` | `CONFIGS.md`; `configurations/folds/` |

## What reproduces and what does not, in one line each

The descriptor pipeline reproduces to four decimals on a different container. The neural pipeline does not:
the same data, code, fold and seed selected a different checkpoint and moved fold-0 L2 from 74.16 to 77.86,
because the archived container's library versions were never recorded. The archived numbers are the record;
this repository carries the code, including the corrected port, without claiming it regenerates them. The
full statement, with the table, is in the Drive folder's README.
