# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: preprocessing/validate_cache.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
import sys, os
import numpy as np
sys.path.insert(0, '/downloads/phytmo_port')
import train_grid as tg

X, Y, S, EX = tg.load()
print('X', X.shape, 'Y', Y.shape)
print('windows total', len(Y), 'subjects', len(set(S)))
print('SQT windows', int((EX == 'SQT').sum()), 'KFE windows', int((EX == 'KFE').sum()))
folds = tg.folds_for(S, 1)
tot = 0
for k, held in enumerate(folds):
    te = np.isin(S, held)
    sq = te & (EX == 'SQT')
    print('fold %d held=%s n_test=%d n_train=%d sq=%d kfe=%d' % (
        k, '|'.join(held), te.sum(), (~te).sum(), sq.sum(), (te & (EX == 'KFE')).sum()))
    tot += te.sum()
print('sum test', tot)
# per-subject window counts for squat, to compare with the 26-subject analysis set
sub_sq = {}
for s in sorted(set(S)):
    m = (S == s) & (EX == 'SQT')
    if m.sum():
        sub_sq[s] = int(m.sum())
print('squat subjects', len(sub_sq))
print('kfe subjects', len(set(S[(EX == 'KFE')])))
