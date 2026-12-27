"""Parameter matched architectures with BOS factual readout."""
import math
import torch
import torch.nn.functional as F
import base as E
import parent_study as P # sets D=80, WIDTH=400
KINDS=['CausalLast','PosBOS','ContentBOS','DualGate']
class Model(E.Model):
 def __init__(self,kind):
  super().__init__('SwiGLU');self.kind=kind
 def path(self,x,positional):
  B,S=x.shape
  z=self.emb(x)+(self.pos[:S] if positional else self.pos.mean(0))
  for i,l in enumerate(self.blocks):
   q,k,v=l.qkv(l.n1(z)).reshape(B,z.shape[1],3,E.HEADS,E.D//E.HEADS).permute(2,0,3,1,4).unbind(0)
   if i==len(self.blocks)-1:
    q=q[:,:,:1,:];z=z[:,:1,:]
   a=F.scaled_dot_product_attention(q,k,v,is_causal=False).transpose(1,2).reshape(B,z.shape[1],E.D)
   z=z+l.proj(a);z=z+l.ff(l.n2(z))
  return self.norm(z[:,0])
 def features(self,x):
  if self.kind=='PosBOS':return self.path(x,True),None
  c=self.path(x,False)
  if self.kind=='ContentBOS':return c,None
  o=self.path(x,True)
  # Shared blocks/head, no extra gate vector: tie existing pos[0] as a content-dependent gate.
  gate=torch.sigmoid((c*self.pos[0]).sum(-1,keepdim=True)/math.sqrt(E.D))
  return gate*c+(1-gate)*o,gate
 def forward(self,x):
  if self.kind=='CausalLast':return super().forward(x)
  z,g=self.features(x);return self.head(z)
