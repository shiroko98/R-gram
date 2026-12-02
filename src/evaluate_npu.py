"""Fixed paired short-passkey reproduction; no training, sampling, or answer forcing."""
import argparse,fcntl,json,os,subprocess,time,traceback
from pathlib import Path
import torch,torch_npu
from npu_runtime import NPURunner
from rwkv_rosa.native.needle_eval import build_case,clean_decode,answer_scores
from rwkv_rosa.native.gpu_state import IncrementalAddress
from rwkv_rosa.native.cpu_compare import write_json
from third_party.rwkv_lm_v7.tokenizer import TRIE_TOKENIZER
STOPS=(0,65531,65532)
ROOT=Path(__file__).parent

def score(text,secret):
 unclosed='<think>' in text and '</think>' not in text
 final='' if unclosed else text.rsplit('</think>',1)[-1]
 return {'final_hit':answer_scores(final,secret)['passkey_match'],'content_hit':answer_scores(text,secret)['passkey_match'],
         'strict_final':final.strip()==secret,'unclosed_thinking':unclosed,'final_answer_text':final}

@torch.inference_mode()
def run(a):
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True);(out/'cases').mkdir(exist_ok=True)
 locks=ROOT.parent/'locks';locks.mkdir(exist_ok=True)
 lock=open(locks/f'device_{a.device}.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 # Process preflight runs before this program allocates an NPU context.
 proc=subprocess.check_output(['npu-smi','info','-t','proc-mem','-i',str(a.device),'-c','0'],text=True)
 if 'No process' not in proc:raise RuntimeError('NPU has existing process; refusing shared use: '+proc)
 torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(42)
 free,total=torch.npu.mem_get_info(0)
 if free < 50*2**30:raise RuntimeError('Insufficient idle HBM')
 write_json(out/f'preflight_{a.slot}.json',dict(physical_device=a.device,free_bytes=free,total_bytes=total,process_report=proc,pid=os.getpid()))
 status_path=out/f'status_{a.slot}.json'
 def status(phase,**kw):
  write_json(status_path,dict(phase=phase,pid=os.getpid(),physical_device=a.device,**kw))
 status('loading')
 m=json.loads((out/'manifest.json').read_text())
 if bool(m.get('batch_prefill',False))!=a.batch_prefill:raise ValueError('Manifest prefill execution differs from worker request')
 arms=a.arms.split(',');use_rgram='rgram' in arms
 assert arms and len(set(arms))==len(arms) and set(arms)<={'base','rgram'}
 assert set(m.get('arms',arms))==set(arms),'Manifest arms differ from requested model'
 r=NPURunner(m['base'],m['adapter_snapshot'],chunk=a.chunk,load_adapter=use_rgram)
 tokenizer=TRIE_TOKENIZER(str(ROOT/'rwkv_vocab_v20230424.txt'))
 warm=tokenizer.encode('User: 你好。\n\nAssistant:')
 hidden,state=r.features(warm);r.prepare_decode_graph(state)
 r.restore_decode_state(state);eager,es=r.features([33],state);graph=r.decode_step(33)
 r.sync();error=float((eager.float()-graph.float()).abs().max())
 torch.testing.assert_close(graph,eager,rtol=0,atol=0)
 write_json(out/f'graph_audit_{a.slot}.json',dict(status='complete',hidden_max_abs_error=error,eager_top1=int(r.body.head(eager).argmax()),graph_top1=int(r.body.head(graph).argmax()),body_device='npu',adapter_device='cpu' if use_rgram else 'not_loaded',evaluated_arms=arms))
 if a.audit_only:status('audit_complete');return
 if a.batch_size>1:
  from evaluate_npu_batch import evaluate_batches
  evaluate_batches(a,r,tokenizer,m,status)
  return
 specs=m['cases']
 for index in range(a.slot,len(specs),a.workers):
  spec=specs[index];path=out/'cases'/f'{index:04d}.json'
  if path.exists() and not a.resume:raise RuntimeError('Existing case requires explicit --resume: '+str(path))
  if a.resume and path.exists() and json.loads(path.read_text()).get('status')=='complete':
   prior=json.loads(path.read_text())
   assert prior['spec']==spec and len(prior['results'])==2*len(arms)
   assert {(x['arm'],x['mode']) for x in prior['results']}=={(arm,mode) for arm in arms for mode in ('qa','exact_prefix')}
   continue
  case=build_case(tokenizer,spec['length'],spec['depth'],spec['seed'],spec['difficulty'],prompt_template='rwkv')
  assert len(case['answer_ids'])==3,'Expected 3-token 6-digit target'
  status('document_prefill',index=index,length=spec['length'],processed_tokens=0)
  start=time.monotonic();state=None
  for at in range(0,len(case['stem_ids']),a.chunk):
   hidden,state=r.features(case['stem_ids'][at:at+a.chunk],state)
   status('document_prefill',index=index,length=spec['length'],processed_tokens=min(at+a.chunk,spec['length']))
  r.sync();prefill=time.monotonic()-start
  doc_sam=IncrementalAddress() if use_rgram else None
  if doc_sam is not None:doc_sam.prefill(case['stem_ids'])
  record={k:v for k,v in case.items() if k not in ('stem_ids','suffix_ids')}
  record.update(status='running',index=index,spec=spec,document_prefill_seconds=prefill,results=[],physical_device=a.device)
  for mode in ('qa','exact_prefix'):
   h,prompt_state=r.features(case['suffix_ids'][mode],state);h=h[:,-1:].clone()
   sam=doc_sam.clone() if doc_sam is not None else None
   if sam is not None:
    for t in case['suffix_ids'][mode]:sam.update_one(t)
   for arm in arms:
    status('generation',index=index,length=spec['length'],mode=mode,arm=arm,generated_tokens=0)
    r.restore_decode_state(prompt_state);branch=sam.clone() if arm=='rgram' else None;current=h;ids=[];active=0;matches=[];gains=[];began=time.monotonic()
    for step in range(m['max_new_tokens_by_mode'][mode]):
     if arm=='rgram':
      r.adapter.addresses=branch.last
      after=r.adapter.inject_post_norm(current)
      active+=r.adapter.stats.get('rosa_residual_rms',0)>0
      matches.append(int(branch.last.fired_match_lens[0,0]));gains.append(r.adapter.stats.get('rosa_dynamic_scale_max',0))
      logits=r.body.head(after)
     else:logits=r.body.head(current)
     token=int(logits.argmax());ids.append(token)
     if token in STOPS:break
     if step+1 < m['max_new_tokens_by_mode'][mode]:
      current=r.decode_step(token)
      if arm=='rgram':branch.update_one(token)
     if (step+1)%32==0:status('generation',index=index,length=spec['length'],mode=mode,arm=arm,generated_tokens=step+1)
    r.sync();text=clean_decode(tokenizer,ids)
    row=dict(arm=arm,mode=mode,length=spec['length'],case_index=index,generated_ids=ids,generated_text=text,
       **score(text,case['secret']),generated_tokens=len(ids),max_new_tokens=m['max_new_tokens_by_mode'][mode],
       hit_generation_limit=len(ids)==m['max_new_tokens_by_mode'][mode] and ids[-1] not in STOPS,
       decode_seconds=time.monotonic()-began,rosa_nonzero_steps=active,match_tokens=matches,effective_gains=gains)
    record['results'].append(row);write_json(path,record)
    print(json.dumps(dict(index=index,length=spec['length'],depth=spec['depth'],arm=arm,mode=mode,hit=row['final_hit'],tokens=len(ids),prefill_seconds=prefill,decode_seconds=row['decode_seconds']),ensure_ascii=False),flush=True)
  record['status']='complete';write_json(path,record)
 status('complete',cases_assigned=len(range(a.slot,len(specs),a.workers)))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--slot',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--device',type=int,required=True);p.add_argument('--chunk',type=int,default=2048);p.add_argument('--arms',default='base,rgram');p.add_argument('--audit-only',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--batch-size',type=int,default=4,choices=(1,2,4));p.add_argument('--batch-prefill',action='store_true');a=p.parse_args()
 if a.device not in (4,5,6,7):raise ValueError('Only authorized NPUs 4–7')
 try:run(a)
 except BaseException:
  write_json(Path(a.output)/f'failure_{a.slot}.json',dict(error=traceback.format_exc()));raise
