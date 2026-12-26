# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: experiments/experiment_12/summary.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python summary.py
#
import numpy as np, json, csv
r1=json.load(open('results_part1.json')); r2=json.load(open('results_part2.json')); r3=json.load(open('results_part3.json'))
def ms(v): v=np.array(v,float); return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"
def g(rows,ex,key,cfg=None):
    return np.array([x[ex][key] for x in rows if ex in x],float)
out=[]
for cfg in ('modea','w16','base'):
    L1=r1['L1'][cfg]; W=[x for x in r1['L3_window'][cfg]]
    I=r2['identity2'][cfg]; A=r3[cfg]
    d=dict(cfg=cfg,folds=len(I))
    d['L1_acc']=ms([x['acc'] for x in L1]); d['L1_unan']=ms([x['unan'] for x in L1])
    for ex in ('squat','extension','all'):
        w=[x for x in W if x['ex']==ex]
        d[f'{ex}_L3']=ms([x['l3'] for x in w])
        d[f'{ex}_unan']=ms([x['unan'] for x in w])
        d[f'{ex}_agree']=ms([x['win_agree'] for x in w])
        d[f'{ex}_topshare']=ms([x['top_share_mean'] for x in w])
        d[f'{ex}_conc']=ms([x['frac_conc'] for x in w])
        d[f'{ex}_flip']=ms([x['flip_any'] for x in w])
        d[f'{ex}_cshare']=np.array([x['contrib_share'] for x in w]).mean(0).round(3).tolist()
        d[f'{ex}_winacc']=np.array([x['winacc'] for x in w]).mean(0).round(3).tolist()
        d[f'{ex}_fliprate']=np.array([x['flip_rate'] for x in w]).mean(0).round(3).tolist()
        d[f'{ex}_head']=ms([x[ex]['head_b'] for x in I])
        d[f'{ex}_probe']=ms([x[ex]['probe_b'] for x in I])
        d[f'{ex}_loso']=ms([x[ex]['loso_b'] for x in I])
        d[f'{ex}_sprior_acc']=ms([x[ex]['sprior_acc'] for x in I])
        for k in (1,5,15,25): d[f'{ex}_proj{k}']=ms([x[ex][f'proj{k}_b'] for x in I])
        d[f'{ex}_icc_model']=ms([x[ex]['icc_model'] for x in I])
        d[f'{ex}_icc_truth']=ms([x[ex]['icc_truth'] for x in I])
        d[f'{ex}_meanrule']=ms([x['test_'+('squat' if ex=='squat' else 'all')]['mean']['b'] for x in A])
        if ex=='squat':
            d['sq_maxconf']=ms([x['test_squat']['maxconf']['b'] for x in A])
            d['sq_picked']=ms([x['picked_test_b'] for x in A])
            d['sq_picked_rules']=[x['picked_on_val'] for x in A]
            d['sq_diff']=ms([x['test_squat']['maxconf']['b']-x['test_squat']['mean']['b'] for x in A])
    J=r1['identity'][cfg]
    d['probe_id']=ms([x['probe_all'] for x in J])
    d['idvar5']=ms([x['id_energy_top'] for x in J])
    out.append(d)
json.dump(out,open('summary.json','w'),indent=1)
for d in out:
    print('=====',d['cfg'],'folds',d['folds'])
    for k,v in d.items():
        if k in ('cfg','folds'): continue
        print(f'  {k:18s} {v}')
