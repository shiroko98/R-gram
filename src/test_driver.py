"""Two public test scripts share this runner and independently checked reporting code."""
import argparse,csv,hashlib,json,os,subprocess,sys,threading,time,uuid,unicodedata
from datetime import datetime,timezone,timedelta
from pathlib import Path
from fractions import Fraction
from paired_manifest import acquire_manifest
from report_npu import clean_decode,hit
from third_party.rwkv_lm_v7.tokenizer import TRIE_TOKENIZER
ROOT=Path(__file__).resolve().parent.parent
NAMES={'base':'Base model','rgram':'R-gram model'}
MODES=('qa','exact_prefix')

def write_json(path,data):
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temp.replace(path)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def protocol(m):
 value=dict({k:m[k] for k in ('cases','base','adapter_snapshot','checkpoint_step','max_new_tokens_by_mode','prompt_template','primary_metric','sampling_configurations','prefill_chunk')},length_threshold=0.5,length_threshold_inclusive=True)
 if m.get('batch_prefill',False):value['batch_prefill']=True
 return value

def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def length_name(value):return f'{value//1024}K' if value else '无已测档位通过'

def analyze(source,arm,manifest):
 tok=TRIE_TOKENIZER(str(ROOT/'src/rwkv_vocab_v20230424.txt'))
 data={};evidence=[]
 for index,spec in enumerate(manifest['cases']):
  source_index=spec.get('source_index',index)
  p=source/'cases'/f'{source_index:04d}.json'
  if not p.exists():raise ValueError(f'案例未完成：{p}')
  c=json.loads(p.read_text())
  if c.get('status')!='complete' or c['index']!=index or c['spec']!=spec:raise ValueError(f'案例状态/协议不符：{p}')
  for key in ('length','depth','seed','difficulty'):
   if c[key]!=spec[key]:raise ValueError(f'案例{index}的{key}与manifest不一致')
  if len(c['answer_ids'])!=3:raise ValueError(f'案例{index}答案不是3-token口令')
  rows=[z for z in c['results'] if z['arm']==arm]
  if len(rows)!=2 or {z['mode'] for z in rows}!=set(MODES):raise ValueError(f'案例{index}未完成{arm}两项任务')
  for z in rows:
   text=clean_decode(tok,z['generated_ids']);correct=hit(text,c['secret'])
   if text!=z['generated_text'] or correct!=z['final_hit']:raise ValueError(f'案例{index}原始token与记录评分不一致')
   if z['max_new_tokens']!=manifest['max_new_tokens_by_mode'][z['mode']] or z['generated_tokens']!=len(z['generated_ids']) or len(z['generated_ids'])>z['max_new_tokens']:raise ValueError('输出预算不一致')
   data.setdefault((spec['length'],z['mode']),[]).append(correct)
   evidence.append(dict(index=index,mode=z['mode'],correct=correct,generated_tokens=len(z['generated_ids']),source_record=str(p.resolve()),source_record_sha256=sha(p),stem_sha256=c['stem_sha256']))
 rows=[]
 for length in sorted({x['length'] for x in manifest['cases']}):
  n=sum(x['length']==length for x in manifest['cases']);qa=data[length,'qa'];pre=data[length,'exact_prefix']
  if len(qa)!=n or len(pre)!=n:raise ValueError('该长度两项样本未完成')
  q,p=sum(qa),sum(pre);score=Fraction(q+p,2*n)
  rows.append(dict(length_tokens=length,documents=n,qa_correct=q,prefix_correct=p,qa_accuracy=q/n,prefix_accuracy=p/n,composite_accuracy=float(score),passed=score>=Fraction(1,2)))
 passing=[x['length_tokens'] for x in rows if x['passed']]
 return rows,max(passing) if passing else None,evidence

def terminal_table(headers,rows):
 def width(value):
  return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in ('W','F') else 1 for c in str(value))
 cells=[[str(v) for v in row] for row in [headers]+rows]
 widths=[max(width(row[i]) for row in cells) for i in range(len(headers))]
 def border(left,middle,right):return left+middle.join('─'*(n+2) for n in widths)+right
 def row(values):return '│'+'│'.join(' '+v+' '*(n-width(v)+1) for v,n in zip(values,widths))+'│'
 return '\n'.join([border('┌','┬','┐'),row(cells[0]),border('├','┼','┤')]+[row(x) for x in cells[1:]]+[border('└','┴','┘')])

def terminal_report(arm,rows,effective,tables_only=False):
 values=[]
 for r in rows:
  n=r['documents']
  values.append([length_name(r['length_tokens']),f'{r["qa_correct"]}/{n}（{100*r["qa_accuracy"]:.2f}%）',f'{r["prefix_correct"]}/{n}（{100*r["prefix_accuracy"]:.2f}%）',f'{100*r["composite_accuracy"]:.2f}%', '通过' if r['passed'] else '未通过'])
 if tables_only:
  return '\n'.join([NAMES[arm],'',terminal_table(['上下文长度','自然问答准确率','前缀补全准确率','综合任务准确率','是否通过'],values)])
 return '\n'.join([f'{NAMES[arm]}准确率','',
  terminal_table(['上下文长度','自然问答准确率','前缀补全准确率','综合任务准确率','是否通过'],values),'',
  '综合任务准确率＝（自然问答准确率＋前缀补全准确率）÷2。',
  '判定标准：综合任务准确率大于等于50%的档位通过。有效长度＝通过档位中最大的已测文档长度。',
  '',
  '协议：'+'/'.join(length_name(r['length_tokens']) for r in rows)+'，各15文档；QA512、前缀补全128；greedy贪心解码。',
  '评分：只取最终答复的第一个独立六位数字；未闭合thinking判错。参考答案仅用于生成后评分。'])

def report(out,source,arm,manifest,kind,run_id,log):
 rows,effective,evidence=analyze(source,arm,manifest)
 text=[f'# {NAMES[arm]}准确率','',
  '| 上下文长度 | 自然问答准确率 | 前缀补全准确率 | 综合任务准确率 | 是否通过 |',
  '|---|---|---|---|---|']
 for r in rows:
  n=r['documents'];text.append(f'| {length_name(r["length_tokens"])} | {r["qa_correct"]}/{n}（{100*r["qa_accuracy"]:.2f}%） | {r["prefix_correct"]}/{n}（{100*r["prefix_accuracy"]:.2f}%） | {100*r["composite_accuracy"]:.2f}% | {"通过" if r["passed"] else "未通过"} |')
 text+=['','综合任务准确率＝（自然问答准确率＋前缀补全准确率）÷2。',
  '判定标准：综合任务准确率大于等于50%的档位通过。有效长度＝通过档位中最大的已测文档长度。',
  '',
  '协议：'+'/'.join(length_name(r['length_tokens']) for r in rows)+'，各15文档；QA512、前缀补全128；greedy贪心解码。',
  '评分：只取最终答复的第一个独立六位数字；未闭合thinking判错。参考答案仅用于生成后评分。','']
 payload=dict(status='complete',arm=arm,model=NAMES[arm],run_id=run_id,mode=kind,source_directory=str(source.resolve()),protocol=protocol(manifest),protocol_sha256=fingerprint(protocol(manifest)),effective_length_tokens=effective,rows=rows,documents=len(manifest['cases']),generations=len(evidence),criterion='max tested L with (QA_accuracy + prefix_accuracy)/2 >= 0.5',evidence=evidence)
 (out/'准确率与有效长度.md').write_text('\n'.join(text))
 with (out/'准确率与有效长度.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write_json(out/'result.json',payload)
 console=terminal_report(arm,rows,effective)
 (out/'准确率与有效长度.txt').write_text(console+'\n')
 log('\n'+console)
 log(f'结果与日志目录：{out}')
 return payload

class ProgressDisplay:
 def __init__(self,log,handle,lock):
  self.log=log;self.handle=handle;self.lock=lock;self.tty=sys.stdout.isatty();self.bucket=-1;self.last_time=0;self.last_detail=None;self.active=False
 def update(self,done,total,details,force=False):
  done=min(done,total);ratio=done/total if total else 1;filled=int(24*ratio)
  line='评测 ['+'#'*filled+'-'*(24-filled)+f'] {done}/{total} {100*ratio:5.1f}% | {details}'
  now=time.monotonic();bucket=int(ratio*20)
  milestone=force or bucket!=self.bucket or (details!=self.last_detail and now-self.last_time>=10)
  if self.tty:
   with self.lock:print('\r'+line+'\x1b[K',end='',flush=True)
   self.active=True
   if milestone:self.handle.write(line+'\n');self.handle.flush()
  elif milestone:self.log(line)
  if milestone:self.bucket=bucket;self.last_time=now;self.last_detail=details
 def finish(self):
  if self.active:
   with self.lock:print(flush=True)
   self.active=False

def progress_state(out,arm,documents,devices):
 done=0
 for index in range(documents):
  try:c=json.loads((out/'cases'/f'{index:04d}.json').read_text())
  except (FileNotFoundError,json.JSONDecodeError):continue
  done+=sum(z.get('arm')==arm for z in c.get('results',[]))
 details=[]
 for slot,device in enumerate(devices):
  try:s=json.loads((out/f'status_{slot}.json').read_text())
  except (FileNotFoundError,json.JSONDecodeError):s={'phase':'loading'}
  phase=s['phase'];length=length_name(s['length']) if s.get('length') else ''
  if phase=='generation':label='问答' if s.get('mode')=='qa' else '补全'
  else:label={'loading':'加载模型','document_prefill':'预填充','complete':'完成'}.get(phase,phase)
  if s.get('batch_size',1)>1:label+=f' batch={s["batch_size"]}'
  details.append(f'NPU{device}:{length}{label}')
 return done,' | '.join(details)

def select_output(home,run_id,resume=False,archive=False):
 if archive:return home
 if not resume:return home/'sessions'/run_id
 marker=home/'latest_run.json'
 out=Path(json.loads(marker.read_text())['directory']) if marker.exists() else home
 if not (out/'manifest.json').exists():raise ValueError('没有可续跑的记录；请去掉--resume开始新评测，或用--output指定已有运行目录')
 return out

def run(args):
 arm=args.arm;device_ids=[args.device] if args.device is not None else [int(x) for x in (args.devices or '4,5,6,7').split(',')]
 if len(set(device_ids))!=len(device_ids) or not device_ids or any(x not in (4,5,6,7) for x in device_ids):raise ValueError('仅允许不重复的空闲NPU4/5/6/7')
 archive=args.archive
 batch_prefill=getattr(args,'batch_prefill',False)
 if batch_prefill and (archive or args.batch_size==1):raise ValueError('--batch-prefill需要实测模式及--batch-size 2或4')
 default_root=ROOT/'runs'/('archive_review' if archive else 'batch_prefill_256k' if batch_prefill else 'third_party_256k')
 out=Path(args.output).expanduser().resolve() if args.output else (Path(args.output_root).expanduser().resolve() if args.output_root else default_root)/arm
 if out==ROOT or ROOT/'cases' in out.parents or out in ROOT.parents:raise ValueError('输出目录必须使用独立运行目录，不能覆盖主实验')
 out.mkdir(parents=True,exist_ok=True)
 import fcntl
 lock=(out/'test.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 home=out
 run_id=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
 out=select_output(home,run_id,args.resume,archive)
 out.mkdir(parents=True,exist_ok=True)
 # Also lock the concrete run so explicit --output cannot race a home-directory resume.
 if out!=home:
  run_lock=(out/'test.lock').open('a');fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 log_handle=(out/'test.log').open('a',encoding='utf-8');print_lock=threading.Lock()
 def log(message):
  with print_lock:
   print(message,flush=True);log_handle.write(message+'\n');log_handle.flush()
 log(f'\n===== {NAMES[arm]}测试开始 {run_id} =====')
 if archive:log('归档复算')
 source=ROOT if archive else out
 target=out/'manifest.json'
 if archive:
  manifest=json.loads((ROOT/'manifest.json').read_text())
 elif args.resume:
  if not target.is_file():raise ValueError('续跑目录没有已保存的样例清单')
  manifest=json.loads(target.read_text())
 else:
  template=json.loads((ROOT/'evaluation_manifest.json').read_text())
  manifest=acquire_manifest(ROOT,arm,template)
 if batch_prefill:manifest['batch_prefill']=True
 if target.exists():
  old=json.loads(target.read_text())
  if protocol(old)!=protocol(manifest) or old.get('arms')!=[arm]:raise ValueError('该目录已有不同协议/模型，请使用新的--output目录')
 else:
  own=dict(manifest,arms=[arm],status='prepared',test_mode='archive_rescore' if archive else 'live_single_model',test_run_id=run_id)
  write_json(target,own)
 if not archive:
  write_json(home/'latest_run.json',dict(directory=str(out),run_id=run_id))
  for p in (out/'result.json',):
   if p.exists():p.rename(p.with_name(p.name+'.previous_'+run_id))
  log(f'测试{len(manifest["cases"])}个文档，{2*len(manifest["cases"])}条生成；设备{device_ids}；单卡batch={args.batch_size}；每进程2个CPU线程。')
  write_json(out/'execution.json',dict(batch_size=args.batch_size,batch_prefill=batch_prefill,devices=device_ids,resume=args.resume,started_at=time.time()))
  evaluation_started=time.monotonic()
  env=os.environ.copy();env['OMP_NUM_THREADS']='2';env['MAX_JOBS']='2'
  env['LD_LIBRARY_PATH']='/root/miniconda3/envs/rgram/lib:'+env.get('LD_LIBRARY_PATH','')
  processes=[];threads=[];failures=[]
  def stream(process,slot):
   with (out/f'worker_{slot}.log').open('a',encoding='utf-8') as file:
    for line in process.stdout:
     file.write(line);file.flush()
  progress=ProgressDisplay(log,log_handle,print_lock)
  for slot,device in enumerate(device_ids):
   worker_env=env.copy();worker_env['ASCEND_RT_VISIBLE_DEVICES']=str(device)
   cmd=[sys.executable,'-u',str(ROOT/'src/evaluate_npu.py'),'--output',str(out),'--device',str(device),'--arms',arm,'--slot',str(slot),'--workers',str(len(device_ids)),'--batch-size',str(args.batch_size)]
   if args.resume:cmd.append('--resume')
   if batch_prefill:cmd.append('--batch-prefill')
   proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=worker_env,cwd=ROOT/'src')
   processes.append(proc);thread=threading.Thread(target=stream,args=(proc,slot));thread.start();threads.append(thread)
  try:
   while any(p.poll() is None for p in processes):
    done,details=progress_state(out,arm,len(manifest["cases"]),device_ids)
    progress.update(done,2*len(manifest["cases"]),details)
    time.sleep(1)
  except BaseException:
   for p in processes:
    if p.poll() is None:p.terminate()
   for p in processes:p.wait()
   raise
  finally:
   for t in threads:t.join()
  for slot,p in enumerate(processes):
   if p.returncode:failures.append((device_ids[slot],p.returncode))
  if failures:
   progress.finish()
   raise RuntimeError(f'推理进程失败，见worker日志：{failures}')
  progress.update(2*len(manifest['cases']),2*len(manifest['cases']),'完成',force=True)
  progress.finish()
  execution=json.loads((out/'execution.json').read_text());execution.update(inference_wall_seconds=time.monotonic()-evaluation_started,finished_at=time.time());write_json(out/'execution.json',execution)
 else:
  progress=ProgressDisplay(log,log_handle,print_lock)
  for i,spec in enumerate(manifest['cases']):
   progress.update(2*(i+1),2*len(manifest['cases']),length_name(spec['length'])+' 评分')
  progress.finish()
 payload=report(out,source,arm,manifest,'archive_rescore' if archive else 'live_single_model',run_id,log)
 if not archive:write_json(home/'latest_completed.json',dict(directory=str(out),run_id=run_id))
 log_handle.close()
 if out!=home:run_lock.close()
 lock.close()

if __name__=='__main__':
 p=argparse.ArgumentParser(description='分别实测Base/R-gram的2K至256K记忆准确率，默认NPU4、5、6、7，每卡batch size为4。')
 p.add_argument('--arm',required=True,choices=('base','rgram'))
 devices=p.add_mutually_exclusive_group()
 devices.add_argument('--device',type=int,help='改用单张空闲物理NPU，仅4–7')
 devices.add_argument('--devices',help='空闲物理NPU列表，默认4,5,6,7；各卡独立分配案例')
 p.add_argument('--output-root',help='两脚本共同输出根目录，自动分为base/和rgram/；默认rgram/runs/third_party_256k')
 p.add_argument('--output',help='兼容：显式指定本模型输出目录')
 p.add_argument('--resume',action='store_true',help='显式续跑已有记录；默认每次创建独立运行目录并重新推理')
 p.add_argument('--batch-size',type=int,default=4,choices=(1,2,4),help='单卡同时评测的文档数，默认4；可与--devices结合')
 p.add_argument('--batch-prefill',action='store_true',help='实验选项：文档预填充也使用batch，可能改变BF16数值与准确率；默认关闭')
 p.add_argument('--archive',action='store_true',help='只逐条复算现有主实验；默认写入rgram/runs/archive_review，不执行推理')
 args=p.parse_args()
 try:run(args)
 except Exception as exc:
  print(f'测试失败：{exc}',file=sys.stderr,flush=True);sys.exit(1)
