"""Paraphrase robustness for originally pretrained PairCartesian, matched update budgets."""
import argparse,copy,time,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import base as E
import parent_study as P
import polar as S
MODES=['Baseline','Consistency','Augment','AugmentConsistency','AugmentedPretrain']
NAMES=['T0','T1','T2_original_holdout','A3','A4','A5','A6','H7','H8','H9']
FORMATS=['B P A C R I Q','B R O P A C I','B R O A C I Q','B A C R I Q','B Q I R O A C','B R I Q O A C','B R O A C Q','B R O A C','B P A C R I','B A C Q I R']
TRAIN_AUG=[3,4,5,6]
HOLD=[2,7,8,9]
def views(seed,nfacts=768):
 x,y=E.data(seed,nfacts);v=x[0];n=len(y)
 tok={'B':v[:,0],'P':v[:,1],'A':v[:,2],'C':v[:,3],'R':v[:,4],'I':v[:,5],'Q':v[:,6],'O':torch.full((n,),E.ID['ของ'])}
 xx=[torch.stack([tok[c] for c in f.split()],-1) for f in FORMATS]
 assert all(torch.equal(xx[i],x[i]) for i in range(3))
 assert not set(FORMATS[i] for i in HOLD)&set(FORMATS[i] for i in [0,1]+TRAIN_AUG)
 return xx,y
def choose(i,aug):
 if not aug:return 0,1
 return i%2,TRAIN_AUG[(i//2)%len(TRAIN_AUG)]
def step(m,opt,x,y,idx,i,aug=False,cons=False):
 u,v=choose(i,aug);a,b=x[u][idx],x[v][idx]
 opt.zero_grad(set_to_none=True)
 if a.shape[1]==b.shape[1]:
  za,zb=m(torch.cat([a,b])).chunk(2)
 else:za,zb=m(a),m(b)
 loss=F.cross_entropy(torch.cat([za,zb]),torch.cat([y[idx],y[idx]]))
 if cons:
  T=2.;la,lb=F.log_softmax(za/T,dim=-1),F.log_softmax(zb/T,dim=-1)
  # Stop-gradient symmetric teacher; CE ensures the shared distribution is factual.
  kl=(F.kl_div(la,lb.detach().exp(),reduction='batchmean')+F.kl_div(lb,la.detach().exp(),reduction='batchmean'))*.5*T*T
  loss=loss+.5*kl
 loss.backward();torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.);opt.step()
@torch.no_grad()
def score(m,x,y,old,new):
 row={}
 for name,ids in [('old',old),('new',new)]:
  acc=[E.eval_(m,v[ids],y[ids])[0] for v in x]
  row.update({name+'_'+k:a for k,a in zip(NAMES,acc)})
  row[name+'_seen']=float(np.mean(acc[:2]))
  row[name+'_heldout']=float(np.mean([acc[i] for i in HOLD]))
  row[name+'_aug']=float(np.mean([acc[i] for i in TRAIN_AUG]))
  p=torch.stack([m(x[i][ids]).argmax(-1) for i in HOLD])
  row[name+'_all_hold_correct']=float((p==y[ids]).all(0).float().mean()*100)
  row[name+'_hold_agreement']=float((p==p[0]).all(0).float().mean()*100)
 return row
def makebase(seed,x,y,pre,aug):
 torch.manual_seed(seed+20000);m=E.Model('SwiGLU');opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=0)
 for i,idx in enumerate(pre):step(m,opt,x,y,idx,i,aug,aug)
 return m
def main(a):
 torch.set_num_threads(2);torch.set_num_interop_threads(1);out=a.out;out.mkdir(parents=True,exist_ok=True)
 modes=a.modes;meta=dict(torch=str(torch.__version__),seeds=a.seeds,modes=modes,pre_steps=320,update_steps=240,lr=.08,free=.25,trainable=48000,model_params=276720,batch=32,examples_per_step='16 facts x 2 views; identical sampled fact IDs and update steps',templates=dict(zip(NAMES,FORMATS)),heldout=NAMES[2:3]+NAMES[7:],augmentation='one original view alternated and one of A3-A6 in deterministic balanced cycle; original T2/H7-H9 never passed to train/calibration; original base fixed except AugmentedPretrain',consistency='CE + 0.5 times stop-gradient symmetric KL at T=2, scaled by T^2',calibration='old T0,T1 only, to isolate paraphrase changes; no old examples in update loss',cpu_threads=2)
 (out/'metadata.json').write_text(json.dumps(meta,indent=2));rows=[];bases=[]
 old=torch.arange(256);new=torch.arange(256,512)
 for seed in a.seeds:
  x,y=views(seed);g=torch.Generator().manual_seed(seed+10000)
  pre=torch.randint(256,(320,16),generator=g);upd=torch.randint(256,(240,16),generator=g)+256
  cache={}
  for aug in sorted(set(mode=='AugmentedPretrain' for mode in modes)):
   base=makebase(seed,x,y,pre,aug);cov,sp,_=P.calibrate(base,torch.cat([x[0][old],x[1][old]]));cache[aug]=(base,cov,sp)
   bases.append(dict(seed=seed,base='augmented' if aug else 'original',**score(base,x,y,old,new)))
  P.save(out/'base.csv',bases)
  order=list(modes);np.random.default_rng(seed+5000).shuffle(order)
  for mode in order:
   base,cov,sp=cache[mode=='AugmentedPretrain']
   m,_=P.prepare(base,cov,sp,.25,'PairCartesian',seed)
   assert sum(v.numel() for v in m.parameters() if v.requires_grad)==48000
   assert torch.equal(m(x[0][new[:32]]),base(x[0][new[:32]]))
   opt=torch.optim.AdamW([v for v in m.parameters() if v.requires_grad],lr=.08,weight_decay=0)
   aug=mode in ['Augment','AugmentConsistency','AugmentedPretrain'];cons=mode in ['Consistency','AugmentConsistency','AugmentedPretrain']
   elapsed=0.;t=time.perf_counter()
   for i in range(241):
    if i:step(m,opt,x,y,upd[i-1],i-1,aug,cons)
    if i in [0,120,240]:
     elapsed+=time.perf_counter()-t
     row=dict(seed=seed,mode=mode,step=i,train_seconds=elapsed,**score(m,x,y,old,new),bake_error=float('nan'))
     if i==240:
      row['bake_error']=P.bake(m,x[0][new[:32]])
      print(seed,mode,'old T0',round(row['old_T0'],2),'new T0',round(row['new_T0'],2),'new T2',round(row['new_T2_original_holdout'],2),'new held avg',round(row['new_heldout'],2),'old held avg',round(row['old_heldout'],2),'time',round(elapsed,2),flush=True)
     rows.append(row);t=time.perf_counter()
   P.save(out/'runs.csv',rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33,44,55]);p.add_argument('--modes',nargs='+',default=MODES);p.add_argument('--out',type=Path,default=Path('results'));main(p.parse_args())
