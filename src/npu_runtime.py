"""R-gram inference: immutable BF16 RWKV-7 NPU body, FP32 CPU adapter."""
import json
import warnings
warnings.filterwarnings("ignore", message=r"Cannot create tensor with interal format while allow_internel_format=False.*", category=UserWarning)
from pathlib import Path
import torch
from torch.nn import functional as F
from rwkv_rosa.backbone import load_base_state, infer_config, build_backbone
from rwkv_rosa.native.adapter import CPUImprovedROSA
from rwkv_rosa.native.position import scale_options
from rwkv_rosa.native.cpu_compare import state_hash
from vendor.wkv_npu import wkv

class NPURunner:
    def __init__(self, base, snapshot, chunk=2048, load_adapter=True):
        self.chunk=chunk;self.device='npu';self.decode_graphs={};self.meta=json.loads(Path(snapshot).with_suffix('.json').read_text())
        assert self.meta['position']=='post_norm' and not self.meta['layers'] and self.meta['step']==1800
        state=load_base_state(base)
        assert state_hash(state,self.meta['base_parameter_names'])==self.meta['base_sha256_native_order'],'Base fingerprint mismatch'
        cfg=infer_config(state)
        with torch.device('meta'):
            self.body=build_backbone(cfg,dtype=torch.bfloat16)
        self.body.load_state_dict(state,strict=True,assign=True)
        self.body.eval().requires_grad_(False).to('npu',dtype=torch.bfloat16)
        self.body.head.weight_fp32=self.body.head.weight.detach().float()
        from types import MethodType
        def head_forward(head,x):return F.linear(x.float(),head.weight_fp32)
        self.body.head.forward=MethodType(head_forward,self.body.head)
        if not load_adapter:
            self.adapter=None
            assert all(p.device.type=='npu' and p.dtype==torch.bfloat16 for p in self.body.parameters())
            del state
            return
        embedding=torch.nn.Embedding.from_pretrained(state['emb.weight'].float(),freeze=True)
        self.adapter=CPUImprovedROSA(embedding,position='post_norm',device='cpu',address_impl='compiled_cpu',scale=self.meta['scale'],output_norm=self.meta['output_norm'],**scale_options(self.meta))
        weights=torch.load(snapshot,map_location='cpu',weights_only=True,mmap=True)
        assert state_hash(weights)==self.meta['adapter_state_sha256'],'Adapter fingerprint mismatch'
        self.adapter.load_state_dict(weights,strict=True);self.adapter.eval().requires_grad_(False)
        self.adapter.bind_output_head(self.body.head)
        assert all(p.device.type=='npu' and p.dtype==torch.bfloat16 for p in self.body.parameters())
        assert all(p.device.type=='cpu' and p.dtype==torch.float32 for p in self.adapter.parameters())
        del embedding,state,weights

    @torch.inference_mode()
    def features_chunk(self,ids,state=None):
        """Match native fused BF16 operation boundaries; WKV state is FP32 [key,value]."""
        x=self.body.emb(ids);v_first=None;new=[];B,T,C=x.shape;H=C//64;dtype=x.dtype
        for layer,block in enumerate(self.body.blocks):
            old=None if state is None else state[layer]
            if layer==0:x=block.ln0(x)
            ax=block.ln1(x);att=block.att
            prev=torch.zeros_like(ax[:,:1]) if old is None else old['att_x'].unsqueeze(1)
            delta=torch.cat((prev,ax[:,:-1]),dim=1).float()-ax.float()
            xr,xw,xk,xv,xa,xg=[(ax.float()+delta*p.float()).to(dtype) for p in (att.x_r,att.x_w,att.x_k,att.x_v,att.x_a,att.x_g)]
            r=att.receptance(xr);raw_w=att.w0+torch.tanh(xw@att.w1)@att.w2
            k=att.key(xk);v=att.value(xv)
            if layer==0:v_first=v
            else:
                v12=(xv@att.v1)@att.v2
                v=(v.float()+(v_first.float()-v.float())*torch.sigmoid(att.v0.float()+v12.float())).to(dtype)
            a=torch.sigmoid(att.a0.float()+((xa@att.a1)@att.a2).float()).to(dtype)
            g=torch.sigmoid(xg@att.g1)@att.g2
            kk=F.normalize((k.float()*att.k_k.float()).reshape(B,T,H,64),dim=-1).reshape(B,T,C)
            nk=(-kk).to(dtype);kka=(kk*a.float()).to(dtype)
            k=(k.float()*(1.0-att.k_a.float()+a.float()*att.k_a.float())).to(dtype)
            y,ws=wkv(r,raw_w,k,v,nk,kka,None if old is None else old['wkv'])
            yy=y.float().reshape(B,T,H,64);mean=yy.mean(-1,keepdim=True)
            norm=(yy-mean)*torch.rsqrt((yy-mean).square().mean(-1,keepdim=True)+64e-5)
            norm=norm.reshape(B,T,C)*att.ln_x.weight.float()+att.ln_x.bias.float()
            correction=(r.float().reshape(B,T,H,64)*k.float().reshape(B,T,H,64)*att.r_k.float()).sum(-1,keepdim=True)*v.float().reshape(B,T,H,64)
            y=((norm+correction.reshape(B,T,C))*g.float()).to(dtype)
            x=x+att.output(y)
            fx=block.ln2(x);prev=torch.zeros_like(fx[:,:1]) if old is None else old['ffn_x'].unsqueeze(1)
            mixed=(fx.float()+(torch.cat((prev,fx[:,:-1]),1).float()-fx.float())*block.ffn.x_k.float()).to(dtype)
            act=F.relu(block.ffn.key(mixed)).float().square().to(dtype)
            x=x+block.ffn.value(act)
            new.append({'att_x':ax[:,-1].clone(),'ffn_x':fx[:,-1].clone(),'wkv':ws})
        return self.body.ln_out(x),new

    @torch.inference_mode()
    def features(self,ids,state=None):
        tokens=torch.tensor([ids],device='npu',dtype=torch.long) if not isinstance(ids,torch.Tensor) else ids
        pieces=[]
        for at in range(0,tokens.shape[1],self.chunk):
            hidden,state=self.features_chunk(tokens[:,at:at+self.chunk],state)
            # Callers only need the final hidden for generation. No T*vocab allocation.
        return hidden,state

    def sync(self):torch.npu.synchronize()

    @torch.inference_mode()
    def prepare_decode_graph(self,state):
        batch=state[0]['att_x'].shape[0]
        if batch in self.decode_graphs:
            self.graph_input,self.graph_state,self.graph,self.graph_hidden=self.decode_graphs[batch]
            return
        self.graph_input=torch.zeros((batch,1),device='npu',dtype=torch.long)
        self.graph_state=[{k:v.clone() for k,v in layer.items()} for layer in state]
        stream=torch.npu.Stream();stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(2):self.features_chunk(self.graph_input,self.graph_state)
        torch.npu.current_stream().wait_stream(stream)
        self.graph=torch.npu.NPUGraph()
        with torch.npu.graph(self.graph):
            self.graph_hidden,new=self.features_chunk(self.graph_input,self.graph_state)
            for old,fresh in zip(self.graph_state,new):
                for key in old:old[key].copy_(fresh[key])
        self.sync()
        self.decode_graphs[batch]=(self.graph_input,self.graph_state,self.graph,self.graph_hidden)

    @torch.inference_mode()
    def restore_decode_state(self,state):
        self.prepare_decode_graph(state)
        for old,fresh in zip(self.graph_state,state):
            for key in old:old[key].copy_(fresh[key])

    @torch.inference_mode()
    def decode_step(self,token):
        if isinstance(token,int):
            if self.graph_input.shape[0]!=1:raise ValueError('Batched graph requires one token per document')
            self.graph_input.fill_(token)
        else:
            ids=torch.as_tensor(token,device='npu',dtype=torch.long).reshape(-1,1)
            if ids.shape!=self.graph_input.shape:raise ValueError('Decode batch/token shape mismatch')
            self.graph_input.copy_(ids)
        self.graph.replay()
        return self.graph_hidden
