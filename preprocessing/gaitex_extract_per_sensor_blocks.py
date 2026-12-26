# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: preprocessing/gaitex_extract_per_sensor_blocks.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
import csv,os,sys,math,json
DATA='/tmp/gaitex/data'
TS='/tmp/gaitex/raw1'
IMUS=['Hand_Right','Foot_Left','Foot_Right','LowerLeg_Right','LowerLeg_Left','UpperLeg_Right','UpperLeg_Left','Pelvis','Sternum']
PAIRS=[('LowerLeg_Right','Foot_Right'),('UpperLeg_Right','LowerLeg_Right'),('Pelvis','UpperLeg_Right'),
       ('LowerLeg_Left','Foot_Left'),('UpperLeg_Left','LowerLeg_Left'),('Pelvis','UpperLeg_Left'),('Sternum','Pelvis')]
def qmul(a,b):
    ax,ay,az,aw=a; bx,by,bz,bw=b
    return (aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw, aw*bw-ax*bx-ay*by-az*bz)
def qconj(q): return (-q[0],-q[1],-q[2],q[3])
def qrotvec(q):
    w=max(-1.0,min(1.0,q[3])); ang=2*math.acos(w)
    s=math.sqrt(max(0.0,1-w*w))
    if s<1e-9: return (0.0,0.0,0.0)
    k=ang/s; return (q[0]*k,q[1]*k,q[2]*k)
def qangle(q):
    w=abs(max(-1.0,min(1.0,q[3]))); return 2*math.acos(w)
def stats(v):
    n=len(v); m=sum(v)/n; mn=min(v); mx=max(v)
    sd=math.sqrt(sum((x-m)**2 for x in v)/n) if n>1 else 0.0
    return [m,sd,mn,mx,mx-mn]
def p90(v):
    s=sorted(v); k=min(len(s)-1,int(0.9*(len(s)-1))); return s[k]
def load_trial(path):
    with open(path) as f:
        r=csv.reader(f); hdr=next(r)
        idx={h:i for i,h in enumerate(hdr)}
        alias={'LowerLeg_Right':'Prop1'}
        cols={}
        for im in IMUS:
            g=im if 'XSens_%s_QX'%im in idx else alias.get(im,im)
            cols[im]=[idx['XSens_%s_QX'%g],idx['XSens_%s_QY'%g],idx['XSens_%s_QZ'%g],idx['XSens_%s_QW'%g]]
        t=[];Q=[]
        for row in r:
            if len(row)<37: continue
            t.append(float(row[0]))
            Q.append([(float(row[cols[im][0]]),float(row[cols[im][1]]),float(row[cols[im][2]]),float(row[cols[im][3]])) for im in IMUS])
    return t,Q
def feats(t,Q,lo,hi):
    ii=[i for i,x in enumerate(t) if lo<=x<hi]
    if len(ii)<5: return None,len(ii)
    out=[]; f=[]
    for k in range(9):
        q0=Q[ii[0]][k]; q0c=qconj(q0)
        rv=[qrotvec(qmul(q0c,Q[i][k])) for i in ii]
        for c in range(3):
            f+=stats([r[c] for r in rv])
        sp=[]
        for a,b in zip(ii,ii[1:]):
            dt=t[b]-t[a]
            if dt>0: sp.append(qangle(qmul(qconj(Q[a][k]),Q[b][k]))/dt)
        if sp: f+=[sum(sp)/len(sp),stats(sp)[1],max(sp),p90(sp)]
        else: f+=[0,0,0,0]
    for a,b in PAIRS:
        ka=IMUS.index(a); kb=IMUS.index(b)
        ang=[];rate=[]
        for i,j in zip(ii,ii[1:]):
            rel=qmul(qconj(Q[i][ka]),Q[i][kb]); ang.append(qangle(rel))
            dt=t[j]-t[i]
            if dt>0:
                rel2=qmul(qconj(Q[j][ka]),Q[j][kb]); rate.append(qangle(qmul(qconj(rel),rel2))/dt)
        if not ang: ang=[0.0]
        f+=stats(ang)
        f+=[sum(rate)/len(rate) if rate else 0.0, stats(rate)[1] if rate else 0.0, max(rate) if rate else 0.0]
    f+=[len(ii), t[ii[-1]]-t[ii[0]]]
    return f,len(ii)
def main(ex):
    trials=sorted(f for f in os.listdir(DATA) if f.startswith('xsens_imu_data_segment_registered_') and '_%s.csv'%ex in f)
    rows=[]
    for fn in trials:
        subj=fn.replace('xsens_imu_data_segment_registered_','').replace('_%s.csv'%ex,'')
        t,Q=load_trial(os.path.join(DATA,fn))
        with open(os.path.join(TS,'timestamps_%s_%s.csv'%(subj,ex))) as f:
            for k,r in enumerate(csv.DictReader(f)):
                lo=float(r['temporal_segment_start_[s]']); hi=float(r['temporal_segment_end_[s]'])
                fv,n=feats(t,Q,lo,hi)
                if fv is None: print('SKIP',subj,k,n); continue
                rows.append([subj,ex,r['label'],k]+fv)
        print('done',subj,len(rows),flush=True)
    names=['subject','exercise','label','rep']
    nf=len(rows[0])-4
    names+=['f%d'%i for i in range(nf)]
    out='/tmp/gaitex/features_%s.csv'%ex
    with open(out,'w',newline='') as f:
        w=csv.writer(f); w.writerow(names); w.writerows(rows)
    print('wrote',out,len(rows),'rows',nf,'features')
if __name__=='__main__': main(sys.argv[1])
