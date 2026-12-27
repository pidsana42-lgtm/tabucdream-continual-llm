"""Matched-parameter Transformer pilot on synthetic Thai factual associations."""
import argparse,csv,json,math,time,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
D=160; HEADS=4; LAYERS=2; T=7
WIDTHS={'GELU':1200,'SwiGLU':800,'Rotation':960}
REL=['สีโปรด','เมืองเกิด','อาหารโปรด','อาชีพ']
VALUES=[
'แดง ฟ้า เขียว เหลือง ม่วง ส้ม ชมพู ขาว ดำ เทา น้ำตาล คราม เงิน ทอง ครีม กรมท่า'.split(),
'กรุงเทพ เชียงใหม่ โคราช ขอนแก่น ภูเก็ต ตรัง ระยอง ลำปาง ชลบุรี สุโขทัย พะเยา แพร่ น่าน เลย อุดร สงขลา'.split(),
'ข้าวผัด ผัดไทย ส้มตำ ก๋วยเตี๋ยว ข้าวมันไก่ ต้มยำ โจ๊ก ราดหน้า ขนมจีน ลาบ แกงเขียวหวาน ไข่เจียว ข้าวต้ม หมูปิ้ง สุกี้ ผัดกะเพรา'.split(),
'ครู หมอ วิศวกร นักเขียน พยาบาล ช่างไฟ นักบัญชี นักบิน ทนาย ช่างภาพ นักวิจัย โปรแกรมเมอร์ นักดนตรี เกษตรกร พ่อครัว นักออกแบบ'.split()
]
VOC=['<bos>','บุคคล','ของ','คือ','อะไร']+[f'ก{i:02}' for i in range(64)]+[f'น{i:02}' for i in range(64)]+REL+sum(VALUES,[])
ID={w:i for i,w in enumerate(VOC)}
V=len(VOC)
class FFN(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind;h=WIDTHS[kind]
  self.up=nn.Linear(D,h,bias=False);self.down=nn.Linear(h,D,bias=False)
  if kind=='SwiGLU':self.control=nn.Linear(D,h,bias=False)
  if kind=='Rotation':
   self.control=nn.Linear(D,h//2,bias=False)
   nn.init.normal_(self.control.weight,std=.005)
 def forward(self,x):
  z=self.up(x)
  if self.kind=='GELU':z=F.gelu(z)
  elif self.kind=='SwiGLU':z=F.silu(self.control(x))*z
  else:
   a,b=z.reshape(*z.shape[:-1],-1,2).unbind(-1)
   t=math.pi*torch.tanh(self.control(x)); c,s=t.cos(),t.sin()
   z=F.gelu(torch.stack((c*a-s*b,s*a+c*b),-1).flatten(-2))
  return self.down(z)
class Block(nn.Module):
 def __init__(self,kind):
  super().__init__();self.n1=nn.LayerNorm(D);self.n2=nn.LayerNorm(D)
  self.qkv=nn.Linear(D,D*3,bias=False);self.proj=nn.Linear(D,D,bias=False)
  self.ff=FFN(kind)
 def forward(self,x,last=False):
  B,S,_=x.shape
  q,k,v=self.qkv(self.n1(x)).reshape(B,S,3,HEADS,D//HEADS).permute(2,0,3,1,4).unbind(0)
  if last:
   q=q[:,:,-1:,:];x=x[:,-1:,:]
  a=F.scaled_dot_product_attention(q,k,v,is_causal=not last).transpose(1,2).reshape(B,x.shape[1],D)
  x=x+self.proj(a)
  return x+self.ff(self.n2(x))
class Model(nn.Module):
 def __init__(self,kind):
  super().__init__();self.emb=nn.Embedding(V,D);self.pos=nn.Parameter(torch.empty(T,D))
  nn.init.normal_(self.emb.weight,std=.02);nn.init.normal_(self.pos,std=.02)
  self.blocks=nn.ModuleList(Block(kind) for _ in range(LAYERS));self.norm=nn.LayerNorm(D)
  self.head=nn.Linear(D,V,bias=False)
 def forward(self,x):
  z=self.emb(x)+self.pos[:x.shape[1]]
  for i,l in enumerate(self.blocks):z=l(z,last=(i==LAYERS-1))
  return self.head(self.norm(z[:,-1]))
def data(seed,n):
 rng=np.random.default_rng(seed);ix=rng.permutation(64*64*4)[:n+512]
 A=ix//256;B=ix//4%64;R=ix%4;Y=rng.integers(0,16,len(ix))
 x=[[],[],[]];y=[]
 for a,b,r,v in zip(A,B,R,Y):
  a=f'ก{a:02}';b=f'น{b:02}';r=int(r);rel=REL[r]
  templates=[['<bos>','บุคคล',a,b,rel,'คือ','อะไร'],
       ['<bos>',rel,'ของ','บุคคล',a,b,'คือ'],
       ['<bos>',rel,'ของ',a,b,'คือ','อะไร']]
  for t,words in enumerate(templates):x[t].append([ID[w] for w in words])
  y.append(ID[VALUES[r][v]])
 return torch.tensor(x),torch.tensor(y)
@torch.no_grad()
def eval_(m,x,y):
 m.eval();acc=[]; loss=[]
 for a,b in zip(x.split(128),y.split(128)):
  z=m(a);acc.append((z.argmax(-1)==b).sum().item());loss.append(F.cross_entropy(z,b,reduction='sum').item())
 m.train();return 100*sum(acc)/len(y),sum(loss)/len(y)
def run(kind,n,seed,steps,batch):
 x,y=data(seed,n);g=torch.Generator().manual_seed(seed+10000)
 ids=torch.randint(n,(steps,batch),generator=g);ts=torch.randint(2,(steps,batch),generator=g)
 torch.manual_seed(seed+20000)
 m=Model(kind);p=sum(v.numel() for v in m.parameters())
 opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
 records=[];tim=0;tick=time.perf_counter()
 for i,(idx,tt) in enumerate(zip(ids,ts),1):
  opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x[tt,idx]),y[idx]);loss.backward()
  nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  if i in {steps//4,steps//2,steps}:
   tim+=time.perf_counter()-tick
   a,l=eval_(m,x[0,:n],y[:n]);b,lb=eval_(m,x[1,:n],y[:n]);c,lc=eval_(m,x[2,:n],y[:n])
   unseen,_=eval_(m,x[0,n:],y[n:])
   records.append(dict(kind=kind,facts=n,seed=seed,step=i,params=p,train_question=a,train_statement=b,heldout_template=c,unseen_fact=unseen,loss_question=l,loss_statement=lb,loss_heldout=lc,train_seconds=tim))
   print(f'{kind:8} n={n} seed={seed} step={i} seen={a:.2f}/{b:.2f} held={c:.2f} unseen={unseen:.2f} seconds={tim:.2f}',flush=True)
   tick=time.perf_counter()
 with torch.no_grad():
  bx=x[0,:batch];m.eval()
  for _ in range(10):m(bx)
  tms=[]
  for _ in range(3):
   st=time.perf_counter()
   for _ in range(30):m(bx)
   tms.append((time.perf_counter()-st)/30*1000)
 records[-1]['inference_ms']=float(np.median(tms))
 return records
def save(path,rows):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--steps',type=int,default=200);p.add_argument('--batch',type=int,default=32)
 p.add_argument('--threads',type=int,default=2);p.add_argument('--sizes',type=int,nargs='+',default=[512,2048]);p.add_argument('--seeds',type=int,nargs='+',default=[11,22]);p.add_argument('--out',type=Path,default=Path('results'))
 a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
 meta=dict(torch=torch.__version__,threads=a.threads,steps=a.steps,batch=a.batch,sizes=a.sizes,seeds=a.seeds,params={k:sum(p.numel() for p in Model(k).parameters()) for k in WIDTHS},vocab=V,widths=WIDTHS,dim=D,layers=LAYERS,heads=HEADS,cpu=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'))
 (a.out/'metadata.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
 rows=[]
 for seed in a.seeds:
  for n in a.sizes:
   order=list(WIDTHS);np.random.default_rng(seed+n).shuffle(order)
   for k in order:
    rows.extend(run(k,n,seed,a.steps,a.batch));save(a.out/'runs.csv',rows)
if __name__=='__main__':main()
