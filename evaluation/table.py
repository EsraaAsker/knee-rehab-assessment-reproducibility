# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: evaluation/table.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: xai_level3_per_fold.csv
# INVOKE: imported or run without arguments; see the module body
#
import json,csv,numpy as np
r1=json.load(open('results_part1.json')); r2=json.load(open('results_part2.json')); r3=json.load(open('results_part3.json'))
rows=[]
for cfg in ('modea','w16','base'):
    I={x['fold']:x for x in r2['identity2'][cfg]}
    A={x['fold']:x for x in r3[cfg]}
    L1={x['fold']:x for x in r1['L1'][cfg]}
    W={(x['fold'],x['ex']):x for x in r1['L3_window'][cfg]}
    for F in sorted(I):
        d=dict(arm=cfg,fold=F,n_test=I[F]['all']['n'],
               L1=L1[F]['acc'],L1_window_unanimity=L1[F]['unan'],
               L3=W[(F,'all')]['l3'],SqL3=W[(F,'squat')]['l3'],ExtL3=W[(F,'extension')]['l3'],
               SqL3_window_unanimity=W[(F,'squat')]['unan'],
               SqL3_top_window_share=W[(F,'squat')]['top_share_mean'],
               SqL3_single_window_trials=W[(F,'squat')]['frac_conc'],
               SqL3_LOSO_readout=I[F]['squat']['loso_b'],
               SqL3_train_readout=I[F]['squat']['probe_b'],
               SqL3_subject_prior_acc=I[F]['squat']['sprior_acc'],
               SqL3_icc_model=I[F]['squat']['icc_model'],
               SqL3_icc_truth=I[F]['squat']['icc_truth'],
               ExtL3_icc_model=I[F]['extension']['icc_model'],
               ExtL3_icc_truth=I[F]['extension']['icc_truth'],
               SqL3_mean_rule=A[F]['test_squat']['mean']['b'],
               SqL3_maxconf_rule=A[F]['test_squat']['maxconf']['b'],
               SqL3_rule_picked_on_inner_val=A[F]['picked_on_val'],
               SqL3_that_rule_on_test=A[F]['picked_test_b'])
        rows.append(d)
with open('xai_level3_per_fold.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(open('xai_level3_per_fold.csv').read()[:400])
