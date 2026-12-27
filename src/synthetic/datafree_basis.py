"""Data-free protection pilot: identical update parameterization, different subspace sources."""
import argparse,copy,csv,json,time,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import parent_study as P
import base as E
MODES=['OldPCA_oracle','Random','WeightSVD','NewPCA','Hybrid']
class Additive(nn.Module):
 def __init__(self,layer,U):
  super().__init__(); w=layer.weight.detach().clone()
  self.register_buffer('w0',w);self.register_buffer('U',U.float().contiguous())
  self.register_buffer('scale',w.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-6))
  self.delta=nn.Parameter(torch.zeros(w.shape[0],U.shape[1]))
 def weight(self):return self.w0+(self.delta*self.scale)@self.U.T
 def forward(self,x):return F.linear(x,self.weight())
def normed(A):return A/(A.trace()/A.shape[0]).clamp_min(1e-12)
@torch.no_grad()
def make_basis(base,mode,seed,free,new_cov=None,old_cov=None):
 us={}
 for i,n,ff in P.layers(base):
  key=i,n;w=getattr(ff,n).weight.detach().double();d=w.shape[1];k=int(d*free)//2*2
  if mode=='Random':
   g=torch.Generator().manual_seed(seed+90000+i*100+['up','control','down'].index(n))
   u=torch.linalg.qr(torch.randn(d,k,generator=g,dtype=torch.float64),mode='reduced').Q
  elif mode=='OldPCA_oracle':u=torch.linalg.eigh(old_cov[key])[1][:,:k]
  elif mode=='NewPCA':u=torch.linalg.eigh(new_cov[key])[1][:,:k]
  elif mode=='WeightSVD':u=torch.linalg.eigh(w.T@w)[1][:,:k]
  elif mode=='Hybrid':u=torch.linalg.eigh(normed(w.T@w)+normed(new_cov[key]))[1][:,:k]
  else:raise ValueError(mode)
  assert torch.allclose(u.T@u,torch.eye(k,dtype=u.dtype),atol=1e-9)
  us[key]=u
 return us
def prepare(base,us):
 m=copy.deepcopy(base)
 for p in m.parameters():p.requires_grad_(False)
 for i,n,ff in P.layers(m):setattr(ff,n,Additive(getattr(ff,n),us[i,n]))
 assert sum(p.numel() for p in m.parameters() if p.requires_grad)==48000
 return m
def main(a):
 torch.set_num_threads(2);torch.set_num_interop_threads(1);out=a.out;out.mkdir(parents=True,exist_ok=True)
 meta=dict(seeds=a.seeds,lr=a.lr,free=.25,pre_steps=320,update_steps=240,modes=MODES,torch=str(torch.__version__),params=276720,update_params=48000,scale='full pretrained weight row RMS, identical across modes',new_cov='new facts only, both training templates, no labels',old_cov='oracle only; all other modes use old data exclusively for external diagnostics/evaluation, never to pick basis or update',hybrid='trace-normalized W^T W + trace-normalized new-input second moment, equal weights; bottom 25% eigenvectors',weight_svd='bottom 25% eigenvectors of W^T W for all six FFN matrices, not a replication of LOKI',cpu_threads=2)
 (out/'metadata.json').write_text(json.dumps(meta,indent=2))
 rows=[];base_rows=[];basis_rows=[];old=torch.arange(256);new=torch.arange(256,512);unseen=torch.arange(512,768)
 for seed in a.seeds:
  x,y=E.data(seed,768);torch.manual_seed(seed+20000);base=E.Model('SwiGLU');g=torch.Generator().manual_seed(seed+10000)
  pre=torch.randint(256,(320,16),generator=g);upd=torch.randint(256,(240,16),generator=g)+256
  opt=torch.optim.AdamW(base.parameters(),lr=.002,weight_decay=0)
  for idx in pre:P.train_step(base,opt,x,y,idx)
  base_rows.append(dict(seed=seed,old_seen=P.evaluate(base,x,y,old)[0],old_heldout=P.evaluate(base,x,y,old)[1],new_seen=P.evaluate(base,x,y,new)[0]))
  P.save(out/'base.csv',base_rows)
  # Test-only oracle. No data from this object are passed to data-free basis methods.
  t=time.perf_counter();oc,ospec,_=P.calibrate(base,torch.cat([x[0,old],x[1,old]]));oc_time=time.perf_counter()-t
  t=time.perf_counter();nc,_,_=P.calibrate(base,torch.cat([x[0,new],x[1,new]]));nc_time=time.perf_counter()-t
  order=[(mode,lr) for mode in MODES for lr in a.lr];np.random.default_rng(seed+5000).shuffle(order)
  for mode,lr in order:
   t=time.perf_counter()
   us=make_basis(base,mode,seed,.25,new_cov=nc if mode in ['NewPCA','Hybrid'] else None,old_cov=oc if mode=='OldPCA_oracle' else None)
   basis_seconds=time.perf_counter()-t+(oc_time if mode=='OldPCA_oracle' else nc_time if mode in ['NewPCA','Hybrid'] else 0)
   # Old moments used only after basis constructed, for offline assessment.
   for key,u in us.items():
    c=oc[key];n=nc[key]
    basis_rows.append(dict(seed=seed,mode=mode,lr=lr,layer=key[0],matrix=key[1],old_energy=float(torch.trace(u.T@c@u)/c.trace()),new_energy=float(torch.trace(u.T@n@u)/n.trace())))
   m=prepare(base,us);assert torch.equal(m(x[0,new[:32]]),base(x[0,new[:32]]))
   opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=lr,weight_decay=0)
   elapsed=0.;t=time.perf_counter()
   for step in range(241):
    if step:P.train_step(m,opt,x,y,upd[step-1])
    if step in [0,120,240]:
     elapsed+=time.perf_counter()-t
     row=dict(seed=seed,mode=mode,lr=lr,step=step,trainable=48000,basis_seconds=basis_seconds,train_seconds=elapsed,**P.record(m,base,oc,ospec,.25,x,y,old,new,unseen),bake_error=float('nan'))
     if step==240:
      row['bake_error']=P.bake(m,x[0,new[:32]])
      print(seed,mode,lr,'old',row['old_seen'],'new',row['new_seen'],'held',row['old_heldout'],row['new_heldout'],'seconds',round(elapsed,2),flush=True)
     rows.append(row);t=time.perf_counter()
   P.save(out/'runs.csv',rows);P.save(out/'basis.csv',basis_rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33,44,55]);p.add_argument('--lr',nargs='+',type=float,default=[.04,.08]);p.add_argument('--out',type=Path,default=Path('results'));main(p.parse_args())
