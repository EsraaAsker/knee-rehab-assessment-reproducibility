# WHAT IT DOES: Build per-trial attribution table from archived per-window predictions. Same attribution as the 20 Dec level-3 XAI work: L3 margin per window dw_w = P(E2)_w - P(E1)_w ; trial margin D = mean_w dw_w additive contribution 
# FILE: evaluation/attrib.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
"""Build per-trial attribution table from archived per-window predictions.
Same attribution as the 20 Dec level-3 XAI work:
  L3 margin per window dw_w = P(E2)_w - P(E1)_w ; trial margin D = mean_w dw_w
  additive contribution c_w = (dw_w - D)/4  (exact for a mean-of-windows decision)
  leave-one-window-out flip, window agreement
  L2 margin per window dc_w = P(wrong)_w - P(correct)_w ; contribution similarly
  embedding attribution: g_w = e_w - mean_w e_w  (128-d, sums to 0)
"""
import numpy as np, json
D='/downloads'
L=np.load(f'{D}/labels.npy'); subj=np.load(f'{D}/subj.npy'); tids=np.load(f'{D}/tids.npy',allow_pickle=True)
ex,ec=L//3,L%3
TE={F:np.load(f'{D}/te{F}.npy') for F in range(5)}
rows=[]
for F in range(5):
    z=np.load(f'{D}/infer_f{F}_modea.npz')
    pr=z['probs'].reshape(len(L),4,16).astype(np.float64); emb=z['emb'].reshape(len(L),4,-1).astype(np.float64)
    pt=pr.mean(1)
    l2p=pt[:,3:5].argmax(1)                    # 1 = model says "wrong"
    dw=pr[:,:,6]-pr[:,:,5]                     # per-window L3 margin (E2 minus E1)
    Dm=dw.mean(1)
    c=(dw-Dm[:,None])/4.0
    wpred3=pr[:,:,5:7].argmax(2)
    l3pred=pt[:,5:7].argmax(1)
    agree3=(wpred3==l3pred[:,None]).mean(1)
    unan3=(wpred3==wpred3[:,[0]]).all(1)
    flip3=np.zeros((len(L),4),bool)
    for w in range(4):
        keep=[k for k in range(4) if k!=w]
        flip3[:,w]=pr[:,keep,5:7].mean(1).argmax(1)!=l3pred
    dc=pr[:,:,4]-pr[:,:,3]                     # per-window L2 margin (wrong minus correct)
    D2=dc.mean(1); c2=(dc-D2[:,None])/4.0
    l2pred_w=(pr[:,:,3:5].argmax(2)==1)
    agree2=(l2pred_w==(l2p==1)[:,None]).mean(1)
    em=emb.mean(1); g=emb-em[:,None,:]         # (n,4,128)
    for i in TE[F]:
        rows.append(dict(i=int(i),fold=F,subj=int(subj[i]),ex=int(ex[i]),ec=int(ec[i]),
            l2pred=int(l2p[i]),l3pred=int(l3pred[i]),D=float(Dm[i]),D2=float(D2[i]),
            c0=float(c[i,0]),c1=float(c[i,1]),c2_=float(c[i,2]),c3=float(c[i,3]),
            d0=float(dw[i,0]),d1=float(dw[i,1]),d2=float(dw[i,2]),d3=float(dw[i,3]),
            k0=float(c2[i,0]),k1=float(c2[i,1]),k2_=float(c2[i,2]),k3=float(c2[i,3]),
            agree3=float(agree3[i]),unan3=float(unan3[i]),nflip3=int(flip3[i].sum()),
            agree2=float(agree2[i])))
    np.save(f'{D}/xaierr/g_f{F}.npy', g[TE[F]].astype(np.float32))
    np.save(f'{D}/xaierr/gidx_f{F}.npy', TE[F])
np.save(f'{D}/xaierr/g_order.npy', np.array([r['i'] for r in rows]))
print('rows',len(rows))
import csv
with open(f'{D}/xaierr/trials.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
# population sizes
for name,sel in (('L2pred wrong',[r for r in rows if r['l2pred']==1]),
                 ('L2pred wrong & true wrong',[r for r in rows if r['l2pred']==1 and r['ec']!=0]),
                 ('true wrong (all)',[r for r in rows if r['ec']!=0])):
    from collections import Counter
    print(f"{name}: n={len(sel)} per-ex={Counter(r['ex'] for r in sel)} e1={sum(1 for r in sel if r['ec']==1)} e2={sum(1 for r in sel if r['ec']==2)} subj={len(set(r['subj'] for r in sel))}")
