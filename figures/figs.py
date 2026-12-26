# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: figures/figs.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
import numpy as np, json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':300})
r1=json.load(open('results_part1.json')); r2=json.load(open('results_part2.json')); r3=json.load(open('results_part3.json'))
C_SQ='#1f6fb4'; C_EX='#d1701a'; C_G='#6a6a6a'
def get(rows,ex,key):
    if rows and 'ex' in rows[0]:
        v=[x[key] for x in rows if x['ex']==ex]
    else:
        v=[x[ex][key] for x in rows if ex in x]
    return np.array(v,float)
# ---------- fig1 ----------
rows=r1['L3_window']['modea']
fig,ax=plt.subplots(1,2,figsize=(7.2,2.7))
pos=np.arange(4)
for ex,c,lab in (('squat',C_SQ,'Squat'),('extension',C_EX,'Extension')):
    m=np.array([get(rows,ex,'contrib_share')[:,w] for w in pos]).T
    ax[0].errorbar(pos+(-0.06 if ex=='squat' else 0.06),m.mean(0),yerr=m.std(0),fmt='o-',color=c,label=lab,capsize=2,lw=1.4,ms=4)
    wa=np.array([get(rows,ex,'winacc')[:,w] for w in pos]).T
    ax[1].errorbar(pos+(-0.06 if ex=='squat' else 0.06),wa.mean(0),yerr=wa.std(0),fmt='o-',color=c,label=lab,capsize=2,lw=1.4,ms=4)
ax[0].axhline(1.0,ls=':',color='k',lw=1)
ax[0].set_xticks(pos); ax[0].set_xticklabels(['W1\n0-40%','W2\n20-60%','W3\n40-80%','W4\n60-100%'])
ax[0].set_ylabel('relative |contribution| to L3 margin')
ax[0].set_title('a  Window attribution, L3',loc='left',fontsize=9)
ax[1].set_xticks(pos); ax[1].set_xticklabels(['W1','W2','W3','W4'])
ax[1].set_ylabel('single-window L3 balanced acc.')
ax[1].set_title('b  Each window scored alone',loc='left',fontsize=9)
ax[1].axhline(0.5,ls=':',color='k',lw=1)
ax[0].legend(frameon=False,fontsize=8)
ax[1].legend(frameon=False,fontsize=8)
for a in ax: a.set_ylim(0.3,1.55) if a is ax[0] else a.set_ylim(0.3,1.0)
plt.tight_layout(); plt.savefig('fig1_window_attribution.png',bbox_inches='tight'); plt.close()
# ---------- fig2 ----------
fig,ax=plt.subplots(1,2,figsize=(7.2,2.6))
for ex,c,lab in (('squat',C_SQ,'Squat'),('extension',C_EX,'Extension')):
    t=get(rows,ex,'top_share_mean'); f=get(rows,ex,'frac_conc')
    ax[0].plot(np.arange(5),t,'o-',color=c,label=lab,lw=1.4,ms=4)
    ax[1].plot(np.arange(5),f,'o-',color=c,label=lab,lw=1.4,ms=4)
ax[0].axhline(0.25,ls=':',color='k',lw=1); ax[0].text(4.05,0.255,'even split',fontsize=7,va='bottom',ha='right')
ax[0].set_ylabel('top window share of |deviation|'); ax[0].set_xlabel('fold')
ax[1].set_ylabel('trials with one window >50%'); ax[1].set_xlabel('fold')
ax[0].set_title('a  Concentration of the L3 decision',loc='left',fontsize=9)
ax[1].set_title('b  Trials hinging on a single window',loc='left',fontsize=9)
ax[0].legend(frameon=False,fontsize=8); ax[0].set_ylim(0.2,0.55)
plt.tight_layout(); plt.savefig('fig2_concentration.png',bbox_inches='tight'); plt.close()
# ---------- fig3 ----------
rows2=r2['identity2']['modea']
fig,ax=plt.subplots(1,2,figsize=(7.4,2.7))
ks=[1,5,15,25]
for ex,c,lab in (('squat',C_SQ,'Squat'),('extension',C_EX,'Extension')):
    base=get(rows2,ex,'probe_b'); cur=np.array([get(rows2,ex,f'proj{k}_b') for k in ks]).T
    ax[0].errorbar([0]+ks,np.r_[base.mean(),cur.mean(0)],yerr=np.r_[base.std(),cur.std(0)],fmt='o-',color=c,label=lab,capsize=2,lw=1.4,ms=4)
ax[0].axhline(0.5,ls=':',color='k',lw=1)
ax[0].set_xticks([0]+ks); ax[0].set_xticklabels(['none','1','5','15','25']); ax[0].set_xlabel('participant-identity directions projected out')
ax[0].set_ylabel('L3 balanced acc. (linear readout)')
ax[0].set_title('a  Remove identity from the embedding',loc='left',fontsize=9)
ax[0].legend(frameon=False,fontsize=8)
w=0.2; idx=np.arange(5)
im=get(rows2,'squat','icc_model'); it=get(rows2,'squat','icc_truth')
em=get(rows2,'extension','icc_model'); et=get(rows2,'extension','icc_truth')
ax[1].bar(idx-w*1.5,im,w,color=C_SQ,label='Squat, model output')
ax[1].bar(idx-w*0.5,it,w,color=C_SQ,alpha=0.45,label='Squat, true label')
ax[1].bar(idx+w*0.5,em,w,color=C_EX,label='Extension, model output')
ax[1].bar(idx+w*1.5,et,w,color=C_EX,alpha=0.45,label='Extension, true label')
ax[1].axhline(0,color='k',lw=0.8)
ax[1].set_xticks(idx); ax[1].set_xlabel('fold'); ax[1].set_ylabel('variance share between\nparticipants (ICC)')
ax[1].set_title('b  Participant structure: model vs truth',loc='left',fontsize=9)
ax[1].legend(frameon=False,fontsize=6.5,ncol=2)
plt.tight_layout(); plt.savefig('fig3_identity.png',bbox_inches='tight'); plt.close()
# ---------- fig4 ----------
fig,ax=plt.subplots(figsize=(4.6,2.7))
idx=np.arange(5)
ax.plot(idx,get(rows2,'squat','head_b'),'o-',color='k',label='trained L3 head',lw=1.4,ms=4)
ax.plot(idx,get(rows2,'squat','probe_b'),'s--',color=C_SQ,label='linear readout, train participants',lw=1.2,ms=4)
ax.plot(idx,get(rows2,'squat','loso_b'),'^:',color='#2a9d8f',label='readout transferred, held-out participants',lw=1.2,ms=4)
ax.plot(idx,get(rows2,'squat','sprior_acc'),'v-.',color=C_G,label='participant majority guess (accuracy)',lw=1.2,ms=4)
ax.axhline(0.5,ls=':',color='k',lw=1)
ax.set_xticks(idx); ax.set_xlabel('fold'); ax.set_ylabel('Squat L3 (balanced acc.)'); ax.set_ylim(0.3,1.0)
ax.legend(frameon=False,fontsize=7)
plt.tight_layout(); plt.savefig('fig4_squat_readouts.png',bbox_inches='tight'); plt.close()
# ---------- fig5 ----------
rows3=r3['modea']
fig,ax=plt.subplots(1,2,figsize=(7.2,2.6))
m=[x['test_squat']['mean']['b'] for x in rows3]; mc=[x['test_squat']['maxconf']['b'] for x in rows3]
pk=[x['picked_test_b'] for x in rows3]
ax[0].plot(idx,m,'o-',color=C_G,label='mean of 4 windows (current rule)',lw=1.4,ms=4)
ax[0].plot(idx,mc,'o-',color=C_SQ,label='most confident window',lw=1.4,ms=4)
ax[0].plot(idx,pk,'s--',color='#2a9d8f',label='rule chosen on inner validation',lw=1.2,ms=4)
ax[0].axhline(0.5,ls=':',color='k',lw=1)
ax[0].set_xlabel('fold'); ax[0].set_ylabel('Squat L3 (balanced acc.)'); ax[0].set_title('a  Squat L3 by aggregation rule',loc='left',fontsize=9)
ax[0].legend(frameon=False,fontsize=7)
d=np.array(mc)-np.array(m)
ax[1].bar(idx,d,color=[C_SQ if v>0 else '#b03030' for v in d])
ax[1].axhline(0,color='k',lw=0.8)
ax[1].set_xlabel('fold'); ax[1].set_ylabel('change vs mean rule')
ax[1].set_title('b  Change in Squat L3',loc='left',fontsize=9)
plt.tight_layout(); plt.savefig('fig5_aggregation.png',bbox_inches='tight'); plt.close()
print('figs done')
