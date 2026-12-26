# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: evaluation/build_index.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
import json, numpy as np, glob, os
D='/downloads'
splits=[json.load(open(f'{D}/subject_independent_fold{k}.json')) for k in range(5)]
allids=set()
for s in splits: allids |= set(s['train'])|set(s['inner_val'])|set(s['test'])
print('total trials', len(allids))
# order: subjects numeric, within subject lexicographic
bysub={}
for t in sorted(allids): bysub.setdefault(t.split('/')[0],[]).append(t)
order=[]
for sub in sorted(bysub, key=lambda s:int(s.split('_')[-1])):
    order += sorted(bysub[sub])
print('n order', len(order))
labels=np.array([int(t.split('/')[1]) for t in order])
np.save('tids.npy', np.array(order,dtype=object), allow_pickle=True)
np.save('labels.npy', labels)
subj=np.array([int(t.split('/')[0].split('_')[1]) for t in order])
np.save('subj.npy', subj)
idx={t:i for i,t in enumerate(order)}
for k,s in enumerate(splits):
    np.save(f'te{k}.npy', np.array([idx[t] for t in s['test']]))
print('per-exercise counts', np.bincount(labels//3), 'per-class', np.bincount(labels%3))
print('subjects', len(np.unique(subj)))
print('fold0 test n', len(np.load('te0.npy')))
