"""Knowledge-protected weight rotation: low-energy old activation subspace."""
import argparse,copy,csv,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import base as E
E.D=80;E.HEADS=4;E.WIDTHS={'GELU':600,'SwiGLU':400,'Rotation':480}
MODES=['ProtectedRotation','ProtectedTangent','RandomRotation','ProtectedAdditive']
FRACTIONS=[.50,.25]
LR=.04
def layers(m):
 for i,block in enumerate(m.blocks):
  for name in ['up','control','down']:yield i,name,block.ff

@torch.no_grad()
def calibrate(m,x):
 cov={};counts={};hooks=[]
 for i,n,ff in layers(m):
  key=(i,n);d=getattr(ff,n).in_features
  cov[key]=torch.zeros(d,d,dtype=torch.float64);counts[key]=0
  def hook(mod,inputs,key=key):
   z=inputs[0].detach().reshape(-1,mod.in_features).double()
   cov[key].addmm_(z.T,z);counts[key]+=len(z)
  hooks.append(getattr(ff,n).register_forward_pre_hook(hook))
 m.eval()
 for b in x.split(64):m(b)
 for h in hooks:h.remove()
 spectrum={}
 for key in cov:
  cov[key]/=counts[key]
  val,vec=torch.linalg.eigh(cov[key]);spectrum[key]=(val.clamp_min(0),vec)
 return cov,spectrum,counts

class SubspaceLinear(nn.Module):
 def __init__(self,lay,U,mode):
  super().__init__();w=lay.weight.detach().clone()
  self.register_buffer('w0',w);self.register_buffer('U',U.float().contiguous())
  c=w@self.U
  self.register_buffer('c0',c)
  self.mode=mode
  if mode=='ProtectedAdditive':
   self.register_buffer('scale',c.square().mean(dim=-1,keepdim=True).sqrt().clamp_min(1e-6))
   self.theta=nn.Parameter(torch.zeros_like(c))
  else:self.theta=nn.Parameter(torch.zeros(c.shape[0],c.shape[1]//2))
 def weight(self):
  if self.mode=='ProtectedAdditive':delta=self.theta*self.scale
  else:
   a,b=self.c0.reshape(self.c0.shape[0],-1,2).unbind(-1)
   if self.mode.endswith('Rotation'):
    c,s=self.theta.cos(),self.theta.sin();p,q=c*a-s*b,s*a+c*b
   else:p,q=a-self.theta*b,b+self.theta*a
   delta=torch.stack((p-a,q-b),-1).reshape_as(self.c0)
  return self.w0+delta@self.U.T
 def forward(self,x):return F.linear(x,self.weight())

def basis(spectrum,key,free,mode,seed):
 vals,vec=spectrum[key];d=len(vals);k=int(d*free)//2*2
 if mode=='RandomRotation':
  g=torch.Generator().manual_seed(seed+90000+key[0]*100+['up','control','down'].index(key[1]))
  u=torch.linalg.qr(torch.randn(d,k,generator=g,dtype=torch.float64),mode='reduced').Q
 else:u=vec[:,:k]
 return u

def prepare(base,cov,spectrum,free,mode,seed):
 m=copy.deepcopy(base)
 for p in m.parameters():p.requires_grad_(False)
 meta=[]
 for i,n,ff in layers(m):
  key=(i,n);U=basis(spectrum,key,free,mode,seed)
  vals,vec=spectrum[key]
  c=cov[key];frac=float(torch.trace(U.T@c@U)/torch.trace(c))
  # Old dominant subspace is always the same PCA reference for controls.
  meta.append(dict(seed=seed,mode=mode,free=free,layer=i,matrix=n,input_dim=len(vals),free_dim=U.shape[1],old_energy_fraction=frac,numerical_rank=int((vals>vals.max()*1e-8).sum())))
  setattr(ff,n,SubspaceLinear(getattr(ff,n),U,mode))
 return m,meta

def train_step(m,opt,x,y,idx):
 opt.zero_grad(set_to_none=True);z=m(torch.cat([x[0,idx],x[1,idx]]))
 loss=F.cross_entropy(z,torch.cat([y[idx],y[idx]]));loss.backward()
 nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.);opt.step()
@torch.no_grad()
def evaluate(m,x,y,ids):
 a,l=E.eval_(m,x[0,ids],y[ids]);h,_=E.eval_(m,x[2,ids],y[ids]);return a,h,l
@torch.no_grad()
def record(m,base,cov,spectrum,free,x,y,old,new,unseen):
 row={}
 for label,idx in [('old',old),('new',new),('unseen',unseen)]:
  a,h,l=evaluate(m,x,y,idx);row.update({label+'_seen':a,label+'_heldout':h,label+'_loss':l})
 drift=0.;norm0=0.;impact=0.;out0=0.;protected=0.;normerr=0.
 for (i,n,ff),(_,_,bf) in zip(layers(m),layers(base)):
  lay=getattr(ff,n);w=lay.weight().double();w0=getattr(bf,n).weight.double();dw=w-w0
  c=cov[(i,n)];vals,vec=spectrum[(i,n)];k=int(len(vals)*free)//2*2
  drift+=dw.square().sum().item();norm0+=w0.square().sum().item()
  impact+=((dw@c)*dw).sum().item();out0+=((w0@c)*w0).sum().item()
  protected+=(dw@vec[:,k:]).square().sum().item()
  normerr=max(normerr,(w.norm(dim=-1)-w0.norm(dim=-1)).abs().max().item())
 row.update(weight_relative_drift=math.sqrt(drift/norm0),calibration_linear_relative_rms=math.sqrt(max(0,impact)/out0),protected_weight_relative_drift=math.sqrt(protected/norm0),max_row_norm_error=normerr)
 return row

def save(path,rows):
 tmp=path.with_suffix('.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 tmp.replace(path)

@torch.no_grad()
def bake(m,x):
 m.eval();b=copy.deepcopy(m)
 for _,n,ff in layers(b):
  lay=getattr(ff,n);w=lay.weight().detach();new=nn.Linear(w.shape[1],w.shape[0],bias=False);new.weight.copy_(w);setattr(ff,n,new)
 err=(m(x)-b(x)).abs().max().item()
 assert err<1e-6
 assert sum(p.numel() for p in b.parameters())==276720
 return err

def main(a):
 out=a.out;out.mkdir(exist_ok=True,parents=True);torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
 meta=dict(torch=torch.__version__,seeds=a.seeds,modes=MODES,free_fractions=FRACTIONS,learning_rate=LR,
  pretrain_steps=a.pretrain_steps,update_steps=a.steps,batch=32,threads=a.threads,old_facts=256,new_facts=256,unseen_facts=256,model_params=276720,calibration='all tokens of both trained template views of all old facts; no labels; uncentered covariance of frozen model layer input; no old inputs in update loss',optimizer='AdamW no weight decay, gradient clip 1.0')
 (out/'metadata.json').write_text(json.dumps(meta,indent=2))
 rows=[];bases=[];old=torch.arange(256);new=torch.arange(256,512);unseen=torch.arange(512,768)
 for seed in a.seeds:
  x,y=E.data(seed,768);torch.manual_seed(seed+20000);base=E.Model('SwiGLU')
  g=torch.Generator().manual_seed(seed+10000)
  pre=torch.randint(256,(a.pretrain_steps,16),generator=g);upd=torch.randint(256,(a.steps,16),generator=g)+256
  opt=torch.optim.AdamW(base.parameters(),lr=.002,weight_decay=0)
  for idx in pre:train_step(base,opt,x,y,idx)
  print('BASE',seed,evaluate(base,x,y,old),evaluate(base,x,y,new),flush=True)
  tick=time.perf_counter();cov,sp,counts=calibrate(base,torch.cat([x[0,old],x[1,old]]));cal_sec=time.perf_counter()-tick
  print('CALIBRATION',seed,counts,'seconds',cal_sec,flush=True)
  order=[(f,m) for f in FRACTIONS for m in MODES];np.random.default_rng(seed+5000).shuffle(order)
  for free,mode in order:
   m,bm=prepare(base,cov,sp,free,mode,seed);bases.extend(bm)
   opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=LR,weight_decay=0)
   params=sum(p.numel() for p in m.parameters() if p.requires_grad)
   assert torch.equal(m(x[0,:32]),base(x[0,:32]))
   elapsed=0.;tick=time.perf_counter()
   for i in range(a.steps+1):
    if i:train_step(m,opt,x,y,upd[i-1])
    if i in {0,a.steps//4,a.steps//2,a.steps}:
     elapsed+=time.perf_counter()-tick
     row=dict(seed=seed,mode=mode,free=free,step=i,trainable=params,calibration_seconds=cal_sec,train_seconds=elapsed,**record(m,base,cov,sp,free,x,y,old,new,unseen),bake_error=float('nan'))
     if i==a.steps:
      row['bake_error']=bake(m,x[0,:32])
      print(json.dumps(row),flush=True)
     rows.append(row);tick=time.perf_counter()
   save(out/'runs.csv',rows);save(out/'basis.csv',bases)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33,44,55]);p.add_argument('--pretrain-steps',type=int,default=320);p.add_argument('--steps',type=int,default=240);p.add_argument('--threads',type=int,default=2);p.add_argument('--out',type=Path,default=Path('results'));main(p.parse_args())
