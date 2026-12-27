"""A -> B -> C -> D sequential factual addition without historical examples, mixed order task."""
import argparse,copy,json,time,statistics
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import base as E
import parent_study as P
import datafree_basis as D
import views as V
import order_control as O
from model import Model
MODES=['DualGate-Random','ChannelGate-Random','RoutedGate-Random','RoutedGate-Confidence']
@torch.no_grad()
def probes(base,x,ids,seed,phase,mode):
 # Sample candidate keys from ONLY current new-data token marginals.
 g=torch.Generator().manual_seed(seed+77777+phase*1000)
 v=x[0][ids];draw=torch.randint(len(ids),(3,8192),generator=g)
 keys=torch.stack([v[draw[j],a] for j,a in enumerate([2,3,4])],dim=-1).unique(dim=0)
 keys=keys[torch.randperm(len(keys),generator=g)]
 known=set(map(tuple,v[:,2:5].tolist()))
 keys=keys[torch.tensor([tuple(z) not in known for z in keys.tolist()])][:4096]
 assert len(keys)>=1024
 k=len(keys)
 p0=v[0].expand(k,-1).clone();p1=x[1][ids][0].expand(k,-1).clone()
 for j,(a0,a1) in enumerate([(2,4),(3,5),(4,1)]):p0[:,a0]=keys[:,j];p1[:,a1]=keys[:,j]
 if mode=='Confidence':
  def confidence(qq):return torch.cat([base(z).softmax(-1).amax(-1) for z in qq.split(128)])
  score=(confidence(p0)+confidence(p1))/2
  pick=score.argsort(descending=True)[:1024]
 else:pick=torch.arange(1024)
 dx=torch.cat([p0[pick],p1[pick]])
 dy=torch.cat([(base(z)/2).softmax(-1) for z in dx.split(128)])
 nc,_,_=P.calibrate(base,dx)
 us=D.make_basis(base,'NewPCA',seed,.25,new_cov=nc)
 di=torch.randint(len(dx),(240,32),generator=g)
 return us,dx,dy,di,keys[pick],keys
@torch.no_grad()
def bake(m,test):
 m.eval();ref=m(test);b=copy.deepcopy(m)
 for _,n,ff in P.layers(b):
  w=getattr(ff,n).weight().detach()
  lin=nn.Linear(w.shape[1],w.shape[0],bias=False);lin.weight.copy_(w);setattr(ff,n,lin)
 err=float((b(test)-ref).abs().max());assert err<1e-6
 assert sum(p.numel() for p in b.parameters())==276720
 return b,err
@torch.no_grad()
def score(m,x,y,groups,phase,ox,orr,oy):
 row={};pa=[];ph=[]
 for j,ids in enumerate(groups):
  ss=[E.eval_(m,x[i][ids],y[ids])[0] for i in [0,1]]
  hh=[E.eval_(m,x[i][ids],y[ids])[0] for i in V.HOLD]
  row.update({f'g{j}_seen':float(np.mean(ss)),f'g{j}_T0':ss[0],f'g{j}_held':float(np.mean(hh)),f'g{j}_T2':hh[0]})
  if j<=phase:pa.append(np.mean(ss));ph.append(np.mean(hh))
 row.update(joint_seen=float(np.mean(pa)),joint_held=float(np.mean(ph)),order_acc=O.evaluate(m,ox[256:],orr[256:],oy)[0])
 if m.kind in ['ChannelGate','RoutedGate']:
  row['fact_position_gate']=float(m.gate_logits(x[0][groups[0]]).sigmoid().mean())
  row['order_position_gate']=float(m.gate_logits(ox[256:]).sigmoid().mean())
 else:row.update(fact_position_gate=float('nan'),order_position_gate=float('nan'))
 return row
@torch.no_grad()
def latency(m,x):
 m.eval()
 for _ in range(5):m(x)
 times=[]
 for _ in range(3):
  t=time.perf_counter()
  for j in range(25):m(x)
  times.append((time.perf_counter()-t)/25*1000)
 return statistics.median(times)
def main(a):
 torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);o=a.out;o.mkdir(parents=True,exist_ok=True)
 (o/'metadata.json').write_text(json.dumps(dict(seeds=a.seeds,modes=a.modes,rounds=3,facts_per_group=256,pre_steps=320,update_steps=240,pre_lr=.002,update_lr=.08,model_params=276720,trainable=48000,pre_batch='12 fact pairs + 4 order pairs',edit_batch='16 new fact pairs + 32 generated teacher queries',gate='vector of 80 logits from layer-normalized mean embedding and reused first Q projection, sigmoid position strength; no additional parameters; RoutedGate auxiliary BCE weight .25 during pretraining only, target 0 on facts and 1 on order task; no explicit task label at inference',probes='candidate pool up to 4096 unique keys from current new-data marginals, excludes current new keys; first random 1024 or teacher confidence top 1024; teacher softmax T=2 KL weight 1; no old labels, data or statistics; offline overlap diagnostics only',templates=V.FORMATS,torch=str(torch.__version__),threads=a.threads),indent=2))
 rows=[]
 groups=[torch.arange(i*256,(i+1)*256) for i in range(4)]
 for seed in a.seeds:
  x,y=V.views(seed,1024);ox,orr,oy=O.build(seed);ox[:,1]=E.ID['เงิน'];orr[:,1]=E.ID['เงิน']
  g=torch.Generator().manual_seed(seed+10000);pre=torch.randint(256,(320,12),generator=g);opre=torch.randint(256,(320,4),generator=g)
  upd=[torch.randint(256,(240,16),generator=g)+i*256 for i in range(1,4)]
  bases={}
  # Match initial model independent of probe strategy.
  for kind in dict.fromkeys(m.split('-')[0] for m in a.modes):
   torch.manual_seed(seed+20000);base=Model(kind);assert sum(p.numel() for p in base.parameters())==276720
   opt=torch.optim.AdamW(base.parameters(),lr=.002,weight_decay=0);t=time.perf_counter()
   for idx,oi in zip(pre,opre):
    batch=torch.cat([x[0][idx],x[1][idx],ox[oi],orr[oi]])
    yy=torch.cat([y[idx],y[idx],oy.repeat_interleave(len(oi))])
    opt.zero_grad(set_to_none=True);loss=F.cross_entropy(base(batch),yy)
    if kind=='RoutedGate':
     gl=base.gate_logits(batch);gt=torch.zeros_like(gl);gt[2*len(idx):]=1.
     loss=loss+.25*F.binary_cross_entropy_with_logits(gl,gt)
    loss.backward();nn.utils.clip_grad_norm_(base.parameters(),1.);opt.step()
   bases[kind]=(base,time.perf_counter()-t)
  order=list(a.modes);np.random.default_rng(seed+5000).shuffle(order)
  for mode in order:
   kind,source=mode.split('-');b,pre_sec=bases[kind];base=copy.deepcopy(b)
   row=dict(seed=seed,mode=mode,phase=0,pretrain_seconds=pre_sec,cal_seconds=0.,train_seconds=0.,inference_ms=latency(base,x[0][groups[0][:32]]),probe_old_hits=float('nan'),pool_old_hits=float('nan'),bake_error=float('nan'),**score(base,x,y,groups,0,ox,orr,oy));rows.append(row)
   for phase in [1,2,3]:
    ids=groups[phase];t=time.perf_counter();us,dx,dy,di,keys,pool=probes(base,x,ids,seed,phase,source);cal_sec=time.perf_counter()-t
    # Old labels/keys accessed here ONLY to measure selection quality, never to pick probes.
    oldkeys=set(map(tuple,x[0][torch.cat(groups[:phase]),2:5].tolist()))
    hits=len(oldkeys&set(map(tuple,keys.tolist())));phits=len(oldkeys&set(map(tuple,pool.tolist())))
    m=D.prepare(base,us);assert torch.equal(m(x[0][ids[:32]]),base(x[0][ids[:32]]))
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.08,weight_decay=0);t=time.perf_counter()
    for i,idx in enumerate(upd[phase-1]):
     d=di[i];opt.zero_grad(set_to_none=True);z=m(torch.cat([x[0][idx],x[1][idx]]));ce=F.cross_entropy(z,torch.cat([y[idx],y[idx]]))
     kl=F.kl_div(F.log_softmax(m(dx[d])/2,-1),dy[d],reduction='batchmean')*4
     (ce+kl).backward();nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.);opt.step()
    tr=time.perf_counter()-t;base,err=bake(m,x[0][ids[:32]])
    row=dict(seed=seed,mode=mode,phase=phase,pretrain_seconds=pre_sec,cal_seconds=cal_sec,train_seconds=tr,inference_ms=latency(base,x[0][ids[:32]]),probe_old_hits=hits,pool_old_hits=phits,bake_error=err,**score(base,x,y,groups,phase,ox,orr,oy))
    rows.append(row);P.save(o/'runs.csv',rows)
    print(seed,mode,'phase',phase,'A',round(row['g0_seen'],2),'new',round(row[f'g{phase}_seen'],2),'all',round(row['joint_seen'],2),'held',round(row['joint_held'],2),'order',round(row['order_acc'],2),'hits',hits,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33]);p.add_argument('--modes',nargs='+',default=MODES);p.add_argument('--threads',type=int,default=2);p.add_argument('--out',type=Path,default=Path('results'));main(p.parse_args())
