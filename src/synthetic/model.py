"""Single-pass gated positional encoding, same parameter count as DualGate."""
import torch
import torch.nn.functional as F
import base as E
import previous_model as M
class Model(M.Model):
 def gate_logits(self,x):
  # Reuse Q projection from the first attention block (no new weights).
  e=self.emb(x);s=F.layer_norm(e.mean(1),(E.D,))
  return 4*F.linear(s,self.blocks[0].qkv.weight[:E.D])
 def features(self,x):
  if self.kind not in ('ChannelGate','RoutedGate'):return super().features(x)
  B,S=x.shape;e=self.emb(x);g=self.gate_logits(x).sigmoid()
  common=self.pos.mean(0)
  z=e+common+g[:,None,:]*(self.pos[:S]-common)
  for i,l in enumerate(self.blocks):
   q,k,v=l.qkv(l.n1(z)).reshape(B,z.shape[1],3,E.HEADS,E.D//E.HEADS).permute(2,0,3,1,4).unbind(0)
   if i==len(self.blocks)-1:q=q[:,:,:1,:];z=z[:,:1,:]
   a=F.scaled_dot_product_attention(q,k,v,is_causal=False).transpose(1,2).reshape(B,z.shape[1],E.D)
   z=z+l.proj(a);z=z+l.ff(l.n2(z))
  return self.norm(z[:,0]),g
