"""Order-sensitive positive control: same bag, opposite label, disjoint subject pairs."""
import argparse,time,json
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
import base as E
import parent_study as P
from previous_model import Model,KINDS
def build(seed):
 g=np.random.default_rng(seed+192);pairs=g.permutation(4096)[:512];rows=[]
 for a,b in zip(pairs//64,pairs%64):
  rows.append([E.ID[w] for w in ['<bos>','บุคคล',f'ก{a:02}',f'น{b:02}','สีโปรด','คือ','อะไร']])
 x=torch.tensor(rows);rev=x[:,[0,1,3,2,4,5,6]]
 return x,rev,torch.tensor([E.ID['แดง'],E.ID['ฟ้า']])
@torch.no_grad()
def evaluate(m,x,rev,labels):
 a,b=m(x),m(rev);z=torch.cat([a,b]);y=labels.repeat_interleave(len(x))
 acc=(z.argmax(-1)==y).float().mean().item()*100
 pair=((a.argmax(-1)==labels[0])&(b.argmax(-1)==labels[1])).float().mean().item()*100
 return acc,pair,float((a-b).abs().max())
def main(a):
 torch.set_num_threads(2);torch.set_num_interop_threads(1);out=a.out;out.mkdir(parents=True,exist_ok=True);rows=[]
 (out/'metadata.json').write_text(json.dumps(dict(seeds=a.seeds,steps=100,train_pairs=256,test_pairs=256,task='opposite labels on identical token multiset; red A before B, blue B before A; disjoint pairs; separate fresh model, not continual-learning result'),indent=2))
 for seed in a.seeds:
  x,rev,labels=build(seed);g=torch.Generator().manual_seed(seed+8888);steps=torch.randint(256,(100,16),generator=g)
  for kind in KINDS:
   torch.manual_seed(seed+20000);m=Model(kind);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=0)
   for idx in steps:
    opt.zero_grad(set_to_none=True);z=m(torch.cat([x[idx],rev[idx]]));y=labels.repeat_interleave(len(idx));F.cross_entropy(z,y).backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
   acc,pair,err=evaluate(m,x[256:],rev[256:],labels)
   rows.append(dict(seed=seed,kind=kind,test_acc=acc,both_correct=pair,swapped_logit_max=err))
   print(seed,kind,acc,pair,err,flush=True);P.save(out/'runs.csv',rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33,44,55]);p.add_argument('--out',type=Path,default=Path('order'));main(p.parse_args())
