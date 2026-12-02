"""Small real NPU checks of batch graph cache and exact recurrent state layout."""
import argparse,fcntl,json,subprocess,time
from pathlib import Path
import torch,torch_npu
from npu_runtime import NPURunner
from rwkv_rosa.native.needle_eval import build_case
from third_party.rwkv_lm_v7.tokenizer import TRIE_TOKENIZER
from evaluate_npu_batch import audit_batch_graph,stack_states
from rwkv_rosa.native.cpu_compare import write_json

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--device',type=int,default=5,choices=(4,5,6,7));a=p.parse_args()
 lock=open(f'/mnt/data/Codes/perf/rgram/locks/device_{a.device}.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert 'No process' in subprocess.check_output(['npu-smi','info','-t','proc-mem','-i',str(a.device),'-c','0'],text=True)
 free,total=torch.npu.mem_get_info(0)
 if free<50*2**30:raise RuntimeError('Insufficient idle HBM for graph validation')
 torch.set_num_threads(2);m=json.loads(Path('/mnt/data/Codes/perf/rgram/manifest.json').read_text());runner=NPURunner(m['base'],m['adapter_snapshot'],load_adapter=False)
 tok=TRIE_TOKENIZER('/mnt/data/Codes/perf/rgram/src/rwkv_vocab_v20230424.txt')
 states=[]
 for spec in m['cases'][:4]:
  case=build_case(tok,**{k:spec[k] for k in ('length','depth','seed','difficulty')},prompt_template='rwkv')
  _,state=runner.features(case['stem_ids']);states.append(state)
 audits=[]
 for batch in (1,2,3,4,2,1,4):
  audits.append(audit_batch_graph(runner,stack_states(states[:batch])))
 assert all(item['graph_eager_hidden_max_abs_error']==0 and item['serial_batched_hidden_max_abs_error']==0 for item in audits)
 write_json(a.output,dict(status='complete',audits=audits,graph_batch_cache_switching_verified=True,peak_npu_allocated_bytes=torch.npu.max_memory_allocated(),peak_npu_reserved_bytes=torch.npu.max_memory_reserved()))
 print(a.output.read_text())
if __name__=='__main__':main()
