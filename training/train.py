# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: training/train.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: python train.py BATCH EPOCHS FOLDS LR MODELS OUT PATIENCE PROTOCOLS SEED
#
from __future__ import annotations
import argparse,json,os,random,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,recall_score,confusion_matrix
from data import *
from models import make_model,supcon

def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(max(1,min(6,os.cpu_count() or 1)))
def met(y,p):
 r=recall_score(y,p,average=None,labels=[0,1],zero_division=0);return {'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),'recall_correct':float(r[0]),'recall_incorrect':float(r[1])}
def evaluate(model,loader,device,subject_map=None):
 model.eval();ys=[];ps=[];pr=[];ss=[];ts=[]
 with torch.no_grad():
  for i,e,y,s,t in loader:
   o=model(i.to(device),e.to(device));q=o['logits'].softmax(1).cpu().numpy();ys.extend(y.numpy());ps.extend(q.argmax(1));pr.extend(q[:,1]);ss.extend(s.numpy());ts.extend(t)
 return np.asarray(ys),np.asarray(ps),np.asarray(pr),np.asarray(ss),ts

def run(model_name,protocol,fold,train_idx,test_idx,groups,seed,args,out):
 seed_all(seed);train_idx,val_idx=split_validation(train_idx,groups,seed+fold+100)
 tr_subjects=sorted(set(subjects[train_idx])); smap={s:i for i,s in enumerate(tr_subjects)}
 im,isd,em,es=stats(train_idx)
 tl=DataLoader(DS(train_idx,im,isd,em,es,True),args.batch,True,num_workers=0);vl=DataLoader(DS(val_idx,im,isd,em,es),args.batch,False,num_workers=0);el=DataLoader(DS(test_idx,im,isd,em,es),args.batch,False,num_workers=0)
 model=make_model(model_name,len(tr_subjects)).to('cpu');opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=2e-4);counts=np.bincount(binary[train_idx],minlength=2);w=torch.tensor(np.sqrt(counts.sum()/np.maximum(counts,1))/np.mean(np.sqrt(counts.sum()/np.maximum(counts,1))),dtype=torch.float32);ce=nn.CrossEntropyLoss(weight=w);best=-1.;best_state=None;bad=0;hist=[];t0=time.perf_counter()
 for ep in range(1,args.epochs+1):
  model.train();total=0.
  for i,e,y,s,_ in tl:
   opt.zero_grad();o=model(i,e);loss=ce(o['logits'],y)
   if 'subject_logits' in o:
    ls=torch.tensor([smap.get(int(x),-1) for x in s],dtype=torch.long);valid=ls>=0
    if valid.any():loss=loss+.1*nn.functional.cross_entropy(o['subject_logits'][valid],ls[valid])
   if getattr(model,'use_contrastive',False):loss=loss+.1*supcon(o['embedding'],y,s)
   loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();total+=float(loss)
  vy,vp,_,_,_=evaluate(model,vl,'cpu');vm=met(vy,vp);hist.append({'epoch':ep,'train_loss':total/max(1,len(tl)),**vm})
  if vm['balanced_accuracy']>best:best=vm['balanced_accuracy'];best_state={k:v.detach().clone() for k,v in model.state_dict().items()};bad=0
  else:bad+=1
  if bad>=args.patience:break
 model.load_state_dict(best_state);y,p,prob,s,trial=evaluate(model,el,'cpu');m=met(y,p);m.update({'protocol':protocol,'model':model_name,'fold':fold,'seed':seed,'n_test':len(y),'params':sum(x.numel() for x in model.parameters()),'epochs_used':len(hist),'test_subjects':','.join(map(str,sorted(set(s))))})
 d=out/'artifacts'/protocol;d.mkdir(parents=True,exist_ok=True);torch.save({'model':model.state_dict(),'normalization':{'imu_mean':im,'imu_std':isd,'emg_mean':em,'emg_std':es},'config':vars(args),'model_name':model_name,'protocol':protocol,'fold':fold,'seed':seed},d/f'{model_name}_fold{fold}.pt')
 pd.DataFrame({'trial_id':trial,'subject':s,'true_label':y,'predicted_label':p,'prob_incorrect':prob}).to_csv(d/f'{model_name}_fold{fold}_predictions.csv',index=False)
 pd.DataFrame(confusion_matrix(y,p,labels=[0,1]),index=['true_correct','true_incorrect'],columns=['pred_correct','pred_incorrect']).to_csv(d/f'{model_name}_fold{fold}_confusion.csv')
 (d/f'{model_name}_fold{fold}_history.json').write_text(json.dumps(hist,indent=2));m['cpu_inference_ms_per_window']=float((time.perf_counter()-t0)*1000/max(1,len(y)))
 return m

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--protocols',default='trial,subject');ap.add_argument('--models',default='CM-SICNet,CNN-baseline,CM-SICNet_no_fusion,CM-SICNet_no_grl,CM-SICNet_no_contrastive');ap.add_argument('--folds',type=int,default=3);ap.add_argument('--epochs',type=int,default=8);ap.add_argument('--patience',type=int,default=2);ap.add_argument('--batch',type=int,default=64);ap.add_argument('--lr',type=float,default=2e-3);ap.add_argument('--seed',type=int,default=2026);ap.add_argument('--out',default=str(Path(__file__).parent/'results'));args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True);rows=[]
 for protocol in args.protocols.split(','):
  groups=trial_ids if protocol=='trial' else subjects;splitter=GroupKFold(args.folds)
  for model_name in args.models.split(','):
   for fold,(tr,te) in enumerate(splitter.split(np.zeros(N),binary,groups)):
    print(f'{protocol} {model_name} fold={fold}',flush=True);r=run(model_name,protocol,fold,tr,te,groups,args.seed,args,out);rows.append(r);pd.DataFrame(rows).to_csv(out/'fold_metrics.csv',index=False)
 df=pd.DataFrame(rows);df.to_csv(out/'fold_metrics.csv',index=False)
 agg=[]
 for (protocol,model),g in df.groupby(['protocol','model']):
  for metric in ['accuracy','balanced_accuracy','macro_f1','recall_correct','recall_incorrect']:
   agg.append({'protocol':protocol,'model':model,'metric':metric,'mean':g[metric].mean(),'std':g[metric].std(ddof=1),'n_folds':len(g)})
 pd.DataFrame(agg).to_csv(out/'summary_long.csv',index=False);pd.DataFrame(agg).pivot_table(index=['protocol','model'],columns='metric',values=['mean','std']).to_csv(out/'summary_table.csv')
 (out/'config.json').write_text(json.dumps(vars(args),indent=2));print(df.to_string(index=False));print(pd.DataFrame(agg).to_string(index=False))
if __name__=='__main__':main()
