# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: experiments/experiment_13/figs.py
# READS: the inputs named below, plus anything passed as an argument or environment variable
# WRITES: the outputs named below, or the paths given as arguments
# INVOKE: python figs.py
#
import numpy as np, pandas as pd, json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
D='/downloads/xaierr'
S=json.load(open(f'{D}/results_stats.json')); C=json.load(open(f'{D}/results_perm.json')); C2=json.load(open(f'{D}/results_control.json')); P2=json.load(open(f'{D}/results_perm2.json'))
df=pd.read_csv(f'{D}/trials.csv'); P1=df[(df.l2pred==1)&(df.ec!=0)]
COLS=['c0','c1','c2_','c3']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':300})
def bootmean(vals,groups,B=1500,seed=0):
    rng=np.random.default_rng(seed); subs=np.unique(groups); idx=[np.where(groups==s)[0] for s in subs]; out=[]
    for _ in range(B):
        pick=rng.integers(0,len(subs),len(subs)); ii=np.concatenate([idx[j] for j in pick]); out.append(vals[ii].mean())
    return float(np.mean(vals)),float(np.percentile(out,2.5)),float(np.percentile(out,97.5))
# ---- fig1: attribution profile by true error type
fig,axes=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
for ax,ex,title in ((axes[0],0,'Squat'),(axes[1],1,'Extension')):
    d=P1[P1.ex==ex]; g=d.subj.values
    w=np.arange(4); off=0.18
    for j,(cl,col,lab) in enumerate(((1,'#4C72B0','Error-1'),(2,'#C44E52','Error-2'))):
        m=d.ec.values==cl; vals=[]
        for k in range(4):
            mu,lo,hi=bootmean(d[COLS[k]].values[m],g[m],seed=k)
            vals.append((mu,lo,hi))
        v=np.array(vals)
        ax.bar(w+(j-0.5)*off,v[:,0],off*0.92,color=col,label=f'{lab} (n={int(m.sum())})',alpha=.9)
        ax.errorbar(w+(j-0.5)*off,v[:,0],yerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],fmt='none',ecolor='k',lw=.8,capsize=2)
    ax.axhline(0,color='k',lw=.8)
    ax.set_xticks(w); ax.set_xticklabels(['W1\n0-40%','W2\n20-60%','W3\n40-80%','W4\n60-100%'])
    ax.set_title(f'{title} (n={len(d)})',fontsize=9)
    ax.set_xlabel('window position in the repetition')
axes[0].set_ylabel('attribution to the L3 decision\n(contribution to the E2-minus-E1 margin)')
axes[0].legend(frameon=False,fontsize=7.5,loc='lower left')
fig.tight_layout(); fig.savefig(f'{D}/fig1_attribution_profile.png',bbox_inches='tight'); plt.close(fig)
# ---- fig2: AUC comparison
fig,ax=plt.subplots(figsize=(7.2,3.4))
keys=[('model','model decision (L3 margin)','#333333'),('c_l3','L3 attribution (window pattern)','#4C72B0'),
      ('c_l2','C/W attribution (window pattern)','#55A868'),('emb','representation attribution','#8172B2'),
      ('D+c_l3','decision + attribution','#CCB974')]
labels=['Squat','Extension','Pooled']; x=np.arange(3); wdt=0.16
for i,(k,lab,col) in enumerate(keys):
    pts=[];err=[]
    for exname in ('squat','extension','pooled'):
        o=S[f'P1|{exname}']['auc'][k]; pts.append(o['point']); err.append([o['point']-o['ci'][0],o['ci'][1]-o['point']])
    err=np.array(err).T
    ax.bar(x+(i-2)*wdt,pts,wdt*0.9,color=col,label=lab)
    ax.errorbar(x+(i-2)*wdt,pts,yerr=err,fmt='none',ecolor='k',lw=.8,capsize=2)
ax.axhline(0.5,color='k',ls='--',lw=.9); ax.text(2.42,0.51,'chance',fontsize=7,ha='right')
ax.set_xticks(x); ax.set_xticklabels([f'{l}\n(n=296/487/830)' if False else l for l in labels])
ax.set_ylabel('AUC, true Error-1 vs Error-2\n(subject-disjoint, 95% CI)'); ax.set_ylim(0.2,1.0)
ax.legend(frameon=False,fontsize=7,ncol=3,loc='upper center',bbox_to_anchor=(0.5,-0.13))
fig.tight_layout(); fig.savefig(f'{D}/fig2_auc_comparison.png',bbox_inches='tight'); plt.close(fig)
# ---- fig3: within vs cross subject
fig,ax=plt.subplots(figsize=(6.2,3.0))
cats=['Squat\ncross-subject','Squat\nwithin-subject','Extension\ncross-subject','Extension\nwithin-subject']
attr=[];mod=[]
for exname in ('squat','extension'):
    o=S[f'P1|{exname}']
    attr += [o['auc']['c_l3']['point'], o['within_c_l3']['auc']]
    mod  += [o['auc']['model']['point'], float(np.median(list(o['per_subject_auc']['model'].values())))]
x=np.arange(4); wdt=0.36
ax.bar(x-wdt/2,attr,wdt*0.92,color='#4C72B0',label='attribution pattern')
ax.bar(x+wdt/2,mod,wdt*0.92,color='#333333',label='model decision')
for i,(a,m) in enumerate(zip(attr,mod)):
    ax.text(i-wdt/2,a+0.02,f'{a:.2f}',ha='center',fontsize=7)
    ax.text(i+wdt/2,m+0.02,f'{m:.2f}',ha='center',fontsize=7)
ax.axhline(0.5,color='k',ls='--',lw=.9); ax.text(3.45,0.52,'chance',fontsize=7,ha='right')
ax.set_xticks(x); ax.set_xticklabels(cats,fontsize=7.5); ax.set_ylim(0,1.12)
ax.set_ylabel('AUC, true Error-1 vs Error-2')
ax.legend(frameon=False,fontsize=7.5,ncol=2,loc='upper center',bbox_to_anchor=(0.5,-0.2))
ax.set_title('both work inside a participant; only the decision works across participants',fontsize=8.5)
fig.tight_layout(); fig.savefig(f'{D}/fig3_within_vs_cross.png',bbox_inches='tight'); plt.close(fig)
# ---- fig4: fingerprint
fig,ax=plt.subplots(figsize=(5.4,2.9))
cats=[('all','all wrong trials'),('withinE1','Error-1 only'),('withinE2','Error-2 only')]
x=np.arange(3); wdt=0.36
for j,(exname,exlab,col) in enumerate((('squat','Squat','#4C72B0'),('extension','Extension','#C44E52'))):
    vals=[];ch=[]
    for c,_ in cats:
        if c=='all': k=f'knn1|P1|{exname}'
        else: k=f'knn1_{c}|P1|{exname}'
        src = C if c=='all' else P2
        vals.append(100*src[k]['acc']); ch.append(100*src[k]['chance'])
    ax.bar(x+(j-0.5)*wdt,vals,wdt*0.9,color=col,label=exlab)
    ax.scatter(x+(j-0.5)*wdt,ch,marker='_',color='k',s=90,zorder=3,label='chance' if j==0 else None)
ax.set_xticks(x); ax.set_xticklabels([c[1] for c in cats]); ax.set_ylabel('nearest-neighbour\nparticipant identification (%)')
ax.set_ylim(0,70); ax.legend(frameon=False,fontsize=7.5)
ax.set_title('the attribution pattern is a participant fingerprint',fontsize=8.5)
fig.tight_layout(); fig.savefig(f'{D}/fig4_fingerprint.png',bbox_inches='tight'); plt.close(fig)
print('figures written')
