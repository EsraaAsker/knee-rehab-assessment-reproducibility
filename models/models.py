# WHAT IT DOES: see the code below; no module docstring was written for this script.
# FILE: models/models.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,lam):ctx.lam=lam;return x.view_as(x)
    @staticmethod
    def backward(ctx,g):return -ctx.lam*g,None

def grl(x,lam):return GRL.apply(x,lam)

class MSConv(nn.Module):
    def __init__(self,cin,cout=48):
        super().__init__(); each=cout//3
        self.branches=nn.ModuleList([nn.Sequential(nn.Conv1d(cin,each,k,padding=k//2),nn.BatchNorm1d(each),nn.GELU()) for k in (3,7,15)])
        self.pool=nn.MaxPool1d(2,2)
    def forward(self,x):return self.pool(torch.cat([b(x) for b in self.branches],1))

class CM_SICNet(nn.Module):
    def __init__(self,n_subjects=31,use_fusion=True,use_grl=True,use_contrastive=True):
        super().__init__();self.use_fusion=use_fusion;self.use_grl=use_grl;self.use_contrastive=use_contrastive
        self.imu=MSConv(48,48);self.emg=MSConv(8,48)
        self.imu_proj=nn.Conv1d(48,64,1);self.emg_proj=nn.Conv1d(48,64,1)
        self.cross_i=nn.MultiheadAttention(64,4,batch_first=True,dropout=.1);self.cross_e=nn.MultiheadAttention(64,4,batch_first=True,dropout=.1)
        self.gate=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
        self.shared=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,128),nn.GELU(),nn.Dropout(.15))
        self.task=nn.Linear(128,2);self.subject=nn.Linear(128,n_subjects)
    def forward(self,imu,emg,subject_train=False):
        i=self.imu_proj(self.imu(imu)).transpose(1,2);e=self.emg_proj(self.emg(emg)).transpose(1,2);n=min(i.size(1),e.size(1));i=i[:,:n];e=e[:,:n]
        if self.use_fusion:
            i2,_=self.cross_i(i,e,e);e2,_=self.cross_e(e,i,i);i=i+i2;e=e+e2;g=torch.sigmoid(self.gate(torch.cat([i,e],-1)));z=g*i+(1-g)*e
        else:z=(i+e)/2
        h=self.shared(z.mean(1));o={'logits':self.task(h),'embedding':h}
        if self.use_grl:o['subject_logits']=self.subject(grl(h,.1))
        return o

class CNNBaseline(nn.Module):
    def __init__(self):
        super().__init__();self.i=nn.Sequential(nn.Conv1d(48,64,7,padding=3),nn.BatchNorm1d(64),nn.GELU(),nn.MaxPool1d(2),nn.Conv1d(64,96,5,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(1));self.e=nn.Sequential(nn.Conv1d(8,32,7,padding=3),nn.BatchNorm1d(32),nn.GELU(),nn.MaxPool1d(2),nn.Conv1d(32,64,5,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(1));self.h=nn.Sequential(nn.Linear(160,128),nn.GELU(),nn.Dropout(.15));self.task=nn.Linear(128,2)
    def forward(self,imu,emg,subject_train=False):h=self.h(torch.cat([self.i(imu).squeeze(-1),self.e(emg).squeeze(-1)],1));return {'logits':self.task(h),'embedding':h}

def make_model(name,n_subjects=31):
    if name=='CM-SICNet':return CM_SICNet(n_subjects,True,True,True)
    if name=='CM-SICNet_no_fusion':return CM_SICNet(n_subjects,False,True,True)
    if name=='CM-SICNet_no_grl':return CM_SICNet(n_subjects,True,False,True)
    if name=='CM-SICNet_no_contrastive':return CM_SICNet(n_subjects,True,True,False)
    if name=='CNN-baseline':return CNNBaseline()
    raise ValueError(name)

def supcon(z,y,s,temp=.1):
    z=F.normalize(z,dim=1);sim=z@z.T/temp;eye=torch.eye(len(z),device=z.device).bool();sim=sim.masked_fill(eye,-1e9);same=(y[:,None]==y[None,:])&(s[:,None]!=s[None,:])&(~eye);logp=sim-torch.logsumexp(sim,1,keepdim=True);valid=same.sum(1)>0
    if not valid.any():return z.sum()*0
    return -(logp.masked_fill(~same,0).sum(1)[valid]/same.sum(1)[valid]).mean()
