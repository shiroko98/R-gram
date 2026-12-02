import json,time,os
from pathlib import Path
import torch,torch_npu
from torch.nn import functional as F
from vendor.wkv_npu import wkv
from npu_runtime import NPURunner
from rwkv_rosa.native.cpu_compare import write_json
from rwkv_rosa.native.gpu_state import IncrementalAddress
from third_party.rwkv_lm_v7.tokenizer import TRIE_TOKENIZER

def kernel_audit():
 torch.manual_seed(42);B,T,H,N=1,17,4,64
 r,w,k,v,kk,a=[torch.randn(B,T,H*N,dtype=torch.bfloat16) for _ in range(6)]
 kk=F.normalize(kk.float().view(B,T,H,N),dim=-1).view(B,T,H*N).to(torch.bfloat16)
 a=a.sigmoid();neg=-kk;ka=(kk.float()*a.float()).to(torch.bfloat16)
 initial=torch.randn(B,H,N,N)*.01
 y,s=wkv(*[x.npu() for x in (r,w,k,v,neg,ka)],initial.npu());torch.npu.synchronize()
 state=initial.clone();ys=[]
 vals=[x.float().reshape(B,T,H,N) for x in (r,w,k,v,neg,ka)]
 for t in range(T):
  rr,ww,kkk,vv,aa,bb=[x[:,t] for x in vals]
  decay=torch.exp(-.6065306597*torch.sigmoid(ww))
  sa=(state*aa[:,:,:,None]).sum(-2)
  state=state*decay[:,:,:,None]+(bb[:,:,:,None]*sa[:,:,None,:]+kkk[:,:,:,None]*vv[:,:,None,:])
  ys.append((state*rr[:,:,:,None]).sum(-2))
 ref=torch.stack(ys,1).reshape(B,T,H*N).to(torch.bfloat16)
 torch.testing.assert_close(y.cpu(),ref,atol=.02,rtol=.02)
 torch.testing.assert_close(s.cpu(),state,atol=.0001,rtol=.0001)
 return {'output_max_abs':float((y.cpu()-ref).abs().max()),'state_max_abs':float((s.cpu()-state).abs().max()),'tokens':T}

if __name__=='__main__':
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 out=Path('/mnt/data/Codes/perf/rgram');start=time.time()
 print('kernel',flush=True);audit={'kernel':kernel_audit()};print(audit,flush=True)
 print('loading real weights',flush=True)
 r=NPURunner('/hikscale/models/RWKV/rwkv7-g1k-2.9b-20260930-ctx25600.pth','/hikscale/models/ROSA/detailed_needle_gpu_step1800_20261110/adapter-step1800.pth')
 tok=TRIE_TOKENIZER(str(Path(__file__).parent/'rwkv_vocab_v20230424.txt'))
 ids=tok.encode('User: 你好，请介绍一下自己。\n\nAssistant:')
 full,s=r.features(ids);left,s1=r.features(ids[:-1]);right,s2=r.features(ids[-1:],s1)
 split_err=float((full[:,-1:].float()-right.float()).abs().max());logits=r.body.head(full[:,-1:]);split=r.body.head(right)
 audit.update(real_base_hash=r.meta['base_sha256_native_order'],adapter_hash=r.meta['adapter_state_sha256'],step=r.meta['step'],split_hidden_max_abs=split_err,split_top1_equal=int(logits.argmax())==int(split.argmax()),device=torch.npu.get_device_name(),load_and_audit_seconds=time.time()-start)
 print(audit,flush=True)
 sam=IncrementalAddress();sam.prefill(ids)
 h=full[:,-1:];state=s;generated=[]
 for _ in range(40):
  r.adapter.addresses=sam.last;answer=r.body.head(r.adapter.inject_post_norm(h));t=int(answer.argmax());generated.append(t)
  if t in (0,65531,65532):break
  h,state=r.features([t],state);sam.update_one(t)
 audit['generated_ids']=generated;audit['generated_text']=tok.decode([t for t in generated if t not in (0,65531,65532)])
 audit['body_device']='npu';audit['body_dtype']='bfloat16';audit['adapter_device']='cpu';audit['adapter_dtype']='float32';audit['status']='complete'
 write_json(out/'numerical_audit.json',audit);print(json.dumps(audit,ensure_ascii=False),flush=True)
