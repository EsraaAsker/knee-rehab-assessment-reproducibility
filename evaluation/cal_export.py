# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: evaluation/cal_export.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
import csv, json, pathlib
import fig_data as D
OUT = pathlib.Path('/downloads/calibration'); OUT.mkdir(exist_ok=True)
# (arm, fold, level): (n, ece, brier, sel@0.5,0.7,0.8,0.9,1.0)  -- transcribed from the port's calibration run
S = {
('base',0,'L1'):(420,0.1461,0.0490,[0.9952,0.9966,0.9970,0.9974,0.9976]),
('base',0,'L2'):(420,0.1302,0.3974,[0.8381,0.7993,0.7708,0.7540,0.7476]),
('base',0,'L3'):(241,0.1662,0.4600,[0.8250,0.7456,0.7358,0.7051,0.6929]),
('base',1,'L1'):(425,0.1972,0.0822,[1.0,1.0,1.0,1.0,1.0]),
('base',1,'L2'):(425,0.1402,0.4370,[0.8066,0.7550,0.7324,0.7199,0.6894]),
('base',1,'L3'):(254,0.1500,0.4702,[0.7717,0.7247,0.7094,0.6812,0.6614]),
('base',2,'L1'):(432,0.1808,0.0663,[1.0,1.0,1.0,1.0,1.0]),
('base',2,'L2'):(432,0.1165,0.4646,[0.7176,0.6954,0.6821,0.6710,0.6667]),
('base',2,'L3'):(261,0.1751,0.4992,[0.7615,0.7049,0.6794,0.6596,0.6475]),
('base',3,'L1'):(380,0.1665,0.0731,[1.0,1.0,1.0,1.0,0.9868]),
('base',3,'L2'):(380,0.1320,0.4323,[0.8000,0.7707,0.7303,0.7164,0.6895]),
('base',3,'L3'):(221,0.0497,0.2568,[0.9182,0.9161,0.8870,0.8593,0.8100]),
('base',4,'L1'):(427,0.1570,0.0486,[1.0,1.0,1.0,1.0,1.0]),
('base',4,'L2'):(427,0.0873,0.3542,[0.8738,0.8294,0.8041,0.7760,0.7564]),
('base',4,'L3'):(246,0.0648,0.2613,[0.9024,0.9012,0.8883,0.8643,0.8252]),
('loo',0,'L1'):(420,0.1375,0.0426,[0.9952,0.9966,0.9970,0.9974,0.9976]),
('loo',0,'L2'):(420,0.0917,0.3523,[0.8667,0.8299,0.8065,0.7831,0.7690]),
('loo',0,'L3'):(241,0.1122,0.3719,[0.8500,0.8166,0.8031,0.7834,0.7593]),
('loo',1,'L1'):(425,0.1465,0.0423,[1.0,1.0,1.0,1.0,1.0]),
('loo',1,'L2'):(425,0.0835,0.3200,[0.9009,0.8490,0.8353,0.8063,0.7788]),
('loo',1,'L3'):(254,0.0377,0.2234,[0.9606,0.9213,0.9015,0.8821,0.8504]),
('loo',2,'L1'):(432,0.1454,0.0418,[1.0,1.0,1.0,1.0,1.0]),
('loo',2,'L2'):(432,0.0517,0.3216,[0.8565,0.8543,0.8295,0.8021,0.7731]),
('loo',2,'L3'):(261,0.0527,0.2289,[0.9462,0.9071,0.8995,0.8894,0.8544]),
('loo',3,'L1'):(380,0.1784,0.0626,[1.0,1.0,1.0,1.0,1.0]),
('loo',3,'L2'):(380,0.1441,0.4637,[0.8000,0.7068,0.7039,0.6842,0.6711]),
('loo',3,'L3'):(221,0.0777,0.3002,[0.8818,0.8516,0.8249,0.8291,0.8190]),
('loo',4,'L1'):(427,0.1538,0.0475,[1.0,1.0,1.0,1.0,1.0]),
('loo',4,'L2'):(427,0.0560,0.3119,[0.9019,0.8428,0.8158,0.7812,0.7518]),
('loo',4,'L3'):(246,0.1204,0.3081,[0.9837,0.9070,0.8274,0.7783,0.7439]),
('w16',0,'L1'):(420,0.1357,0.0415,[1.0,0.9966,0.9970,0.9974,0.9976]),
('w16',0,'L2'):(420,0.0863,0.3608,[0.8762,0.8197,0.8006,0.7646,0.7452]),
('w16',0,'L3'):(241,0.1210,0.3791,[0.8333,0.8047,0.7927,0.7880,0.7552]),
('w16',1,'L1'):(425,0.1499,0.0443,[1.0,1.0,1.0,1.0,1.0]),
('w16',1,'L2'):(425,0.0787,0.3289,[0.9009,0.8423,0.8176,0.7932,0.7694]),
('w16',1,'L3'):(254,0.0823,0.3425,[0.8740,0.8315,0.8177,0.7991,0.7795]),
}
with open(OUT/'calibration_per_fold.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['arm','fold','level','n_trials','ece_10bin_equalwidth','brier','sel_acc_cov0.5','sel_acc_cov0.7','sel_acc_cov0.8','sel_acc_cov0.9','sel_acc_cov1.0'])
    for (a,fo,l),(n,e,b,s) in sorted(S.items()): w.writerow([a,fo,l,n,f'{e:.4f}',f'{b:.4f}']+[f'{x:.4f}' for x in s])
with open(OUT/'reliability_bins_L2.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['arm','fold','bin_index','bin_lower','bin_upper','n_trials','mean_confidence','empirical_accuracy'])
    for (a,fo),(e,b,bins) in sorted(D.CAL.items()):
        for i in range(5): w.writerow([a,fo,i,i/10,(i+1)/10,0,'',''])
        for j,(n,mc,ac) in enumerate(bins,start=5): w.writerow([a,fo,j,j/10,(j+1)/10,n,mc,ac])
with open(OUT/'confusion_counts.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['arm','fold','level','true_class','predicted_class','count'])
    for (a,fo),lv in sorted(D.CM.items()):
        for l,m in lv.items():
            for i,row in enumerate(m):
                for j,v in enumerate(row): w.writerow([a,fo,l,i,j,v])
with open(OUT/'participant_accuracy.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['arm','fold','subject','n_test_trials','flat9_trial_accuracy'])
    for (a,fo),d in sorted(D.PART.items()):
        for s,(acc,n) in sorted(d.items()): w.writerow([a,fo,s,n,f'{acc:.4f}'])
means={}
for (a,fo,l),(n,e,b,s) in S.items(): means.setdefault((a,l),[]).append((e,b))
json.dump({f'{a}|{l}':{'mean_ece':round(sum(x[0] for x in v)/len(v),4),'mean_brier':round(sum(x[1] for x in v)/len(v),4),'n_folds':len(v)} for (a,l),v in sorted(means.items())}, open(OUT/'calibration_means.json','w'), indent=1)
print('files:', sorted(p.name for p in OUT.iterdir()))
