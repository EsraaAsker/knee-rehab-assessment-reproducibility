# KneE-PAD neural grid: off-Manus run, live status

Analysis set: KneE-PAD (Zenodo 12112951, dataset.zip 289,422,480 bytes, md5 7fb619392dd7cb5cf46ed30a8d94f224),
31 subjects, 2,084 trials after the two zero-length EMG arrays are dropped. Protocol: the five
participant-disjoint folds in splits/, 25 epochs, seed 1, her checkpoint rule (inner-validation flat
9-way macro-F1), trial-level mean of four window distributions. Package: her-model-port-package
(port2.py md5 8ff8dbaa0252f4161004a480a8017e9e, eval_port.py md5 379d0abcef556406a2cc2afa42b89a93,
prep.py md5 b91f789f64f533020c3d9210a56ceec3, parity.py md5 a5f3a173541f0d13639c304ec92c5448).

Machine: this sandbox. Python 3.10.12, torch 2.14.1+cpu, scikit-learn 1.7.2, numpy 2.2.6, scipy 1.15.3,
1 vCPU, ~2 GB RAM. Reference box in RUN_ORDER section 6 was 1 vCPU / 1 GB, so timings should be comparable.

Rule: a row is written only after metrics succeeds and eval_f<F>_<C>.json exists. A COMPLETION flag in
flags/ is written at the same moment. Anything without a flag is unfinished, whatever else is on disk.

## Per-run results

| fold | config | L1 | L2 (her rule) | L2 flat | L3 | SqL3 | ExtL3 | probe | ckpt epoch | inner F1 | counts |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fold 0 | base | 0.9976 | 0.7189 | 0.6969 | 0.6798 | 0.4994 | 0.8472 | 0.8537 | 18 | 0.6460 | n_test 420 | n_L3 241 |
| fold 2 | w16 | 1.0000 | 0.7034 | 0.6611 | 0.7364 | 0.7942 | 0.7329 | 0.2078 | 9 | 0.6153 | n_test 432 | n_L3 261 |

Note on the package: as shipped, eval_port.py cannot evaluate w16 at all. Its inference buffer and the
metrics reshape are hardcoded to a 128-wide embedding, and the probe asks for 50 components, so a
16-wide bottleneck raises a broadcast error. Three lines were changed: the buffer width is CFG[cfg],
the reshape is -1, and the probe uses min(50, embedding width), which gives 16 components for w16 as
the paper specifies. Re-running metrics for base fold 0 with the patched file reproduces its eval JSON
byte for byte, so the 128-wide configurations are unaffected. The shipped file is kept as
eval_port.py.orig_shipped and the diff is in the run folder.
| fold 3 | w16 | 1.0000 | 0.7390 | 0.7385 | 0.7506 | 0.5903 | 0.9159 | 0.1948 | 12 | 0.6271 | n_test 380 | n_L3 221 |
| fold 4 | w16 | 1.0000 | 0.7793 | 0.7801 | 0.8661 | 0.9200 | 0.8546 | 0.1305 | 17 | 0.6343 | n_test 427 | n_L3 246 |
| fold 0 | w16 | 0.9976 | 0.6941 | 0.6737 | 0.7636 | 0.5213 | 1.0000 | 0.1924 | 20 | 0.6185 | n_test 420 | n_L3 241 |
| fold 1 | w16 | 1.0000 | 0.7810 | 0.7452 | 0.7762 | 0.7261 | 0.8530 | 0.1540 | 17 | 0.6481 | n_test 425 | n_L3 254 |

Mode A patch, applied 17 Dec 02:15, verified on this machine: the patched port reproduces the pristine
package bit for bit on the EMG-on path (max logit diff 0.0, all four argmaxes agree on a 6-window
batch with shared weights), mode A builds 384,657 parameters with a 64-wide projection input and
use False, and the full model still builds 392,849 with a 128-wide projection. The pre-patch files
are kept as port2.py.premodea and eval_port.py.premodea. This is the same patch, and the same
verification, that was written for the Manus box on 14 December; it is now recorded here because the
mode A folds are the first ones to use it.

## Two conditions on the w16 comparison (17 Dec, main's accuracy points)

**Which base figure is the comparator.** The base arm's five-fold L2 is 71.31 with SD 4.21, from Table 1
and Table 2 of the v70 manuscript. Its five per-fold values are 73.19, 67.71, 67.17, 71.10 and 77.40,
which average to 71.314. An earlier methods draft (KneePaper_Methods_Draft_v44) carries 71.11 (4.11)
with per-fold values 72.15, 67.71, 67.17, 71.10, 77.40. The two differ in exactly one place, fold 0:
72.15 in v44 against 73.19 in v70. Every other fold is identical. The 73.19 is the value with a run
file behind it (the Manus box's eval_f0_base.json, L2 0.7319); the 72.15 has no run file in my records
and I earlier found it untraceable. So 71.31 is the comparator, and 71.11 is the superseded draft value,
not a second rule and not a second analysis set.

One caveat that belongs beside it: the base arm's five folds were produced on the Manus box, the w16
arm's five folds on this machine. The one base fold re-run here, fold 0, gives L2 71.89 against 73.19
there, so the two arms differ slightly in machine as well as in width. The size of that difference is
1.3 points on one fold, small against the arm SDs of 4.1 and 4.2 but not zero.

**Probe widths are not the same.** The identity probe is 50 principal components for base, loo and mode
A (128-wide embeddings) and 16 components for w16 (16-wide embedding, so 16 is all there is). Quoting
w16 at 17.6 against base at 87.2 compares two different probes, not one probe falling. The correct
statement: at each arm's own embedding width, the probe recovers participant identity at 87.2 for base
and 17.6 for w16, chance 3.23 percent. The collapse is real; the like-for-like framing is not.
| fold 0 | modea | 0.9976 | 0.7124 | 0.7223 | 0.6522 | 0.4861 | 0.8148 | 0.8935 | 6 | 0.6040 | n_test 420 | n_L3 241 |
| fold 1 | modea | 1.0000 | 0.6502 | 0.6292 | 0.7557 | 0.5931 | 0.9003 | 0.8767 | 8 | 0.6312 | n_test 425 | n_L3 254 |
| fold 2 | modea | 1.0000 | 0.7041 | 0.6717 | 0.7070 | 0.6867 | 0.7329 | 0.8556 | 14 | 0.6405 | n_test 432 | n_L3 261 |
| fold 3 | modea | 0.9947 | 0.6991 | 0.7099 | 0.7721 | 0.6282 | 0.9535 | 0.8983 | 4 | 0.5597 | n_test 380 | n_L3 221 |
| fold 4 | modea | 1.0000 | 0.7410 | 0.7008 | 0.8206 | 0.8100 | 0.8413 | 0.8872 | 8 | 0.5663 | n_test 427 | n_L3 246 |
