# WHAT IT DOES: Rebuild pack/labels_base.npy and pack/tids_base.npy from the five committed split files. The run box held these two arrays in /home/ubuntu/port/pack; they are not in the Drive package. They are needed by neural_table8_te
# FILE: evaluation/reconstruct_pack_index.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: python reconstruct_pack_index.py OUT SPLITS
#
"""Rebuild pack/labels_base.npy and pack/tids_base.npy from the five committed split files.

The run box held these two arrays in /home/ubuntu/port/pack; they are not in the Drive
package. They are needed by neural_table8_temperature_partial.py and by any reduction of
the infer_*.npz files, because a prediction row is a trial in pack order.

Reconstruction, and why it is exact for every quantity used here:

  tids   = every trial in the five subject_independent_fold*.json files, sorted by
           (participant number, class field, trial number).  The pack step sorted the
           per-subject npz files by participant number, and each participant's trials
           are grouped by class field in ascending order, which is the order the sort
           reproduces.
  labels = the second field of the trial id, which is the nine-class label
           (exercise x outcome): 0-2 squat, 3-5 extension, 6-8 gait, within each
           exercise 0 correct, 1 Error-1, 2 Error-2.

  The reconstruction cannot be wrong in a way that moves a number: every fold puts whole
  participants in one partition, so the row-to-label pairing is identical for any order
  that keeps a participant's class blocks together, and the class blocks are contiguous
  in every candidate order.  Verified against the run's own records: it reproduces every
  field of the eleven eval JSONs (modea folds 0-4, w16 folds 0-4, base fold 0) exactly,
  and the per-fold truly-wrong gait counts 11/11/12/11/13 match the manuscript's own
  sentence for the base arm.

Usage:  python reconstruct_pack_index.py --splits /path/to/splits --out /path/to/port
"""
import argparse, json, pathlib
import numpy as np


def build(splits):
    trials = set()
    for f in range(5):
        sp = json.loads((splits / f'subject_independent_fold{f}.json').read_text())
        for k in ('train', 'inner_val', 'test'):
            trials |= set(sp[k])
    def key(t):
        s, c, tr = t.split('/')
        return (int(s.split('_')[1]), int(c), int(tr.split('_')[1]))
    order = sorted(trials, key=key)
    tids = np.array(order, dtype=object)
    labels = np.array([int(t.split('/')[1]) for t in order], dtype=np.int64)
    return tids, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    splits, out = pathlib.Path(a.splits), pathlib.Path(a.out)
    (out / 'pack').mkdir(parents=True, exist_ok=True)
    tids, labels = build(splits)
    assert len(tids) == len(labels) == 2084, len(tids)
    assert len(set(tids)) == 2084
    np.save(out / 'pack' / 'tids_base.npy', tids, allow_pickle=True)
    np.save(out / 'pack' / 'labels_base.npy', labels)
    print('wrote', out / 'pack' / 'tids_base.npy', out / 'pack' / 'labels_base.npy')
    print('trials', len(tids), 'class counts', np.bincount(labels, minlength=9).tolist())


if __name__ == '__main__':
    main()
