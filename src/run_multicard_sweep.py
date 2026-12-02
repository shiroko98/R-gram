"""Run the fixed four-card comparison sequentially, using only idle NPUs4–7."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
DEVICES=(4,5,6,7)
# Interleave models and batch sizes to avoid deriving a ranking from run order.
PLAN=[('base',2,False),('rgram',4,False),('base',1,False),('rgram',2,False),
      ('base',4,False),('rgram',1,False),('base',4,True),('rgram',4,True)]

def write(path,value):
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)

def main():
 p=argparse.ArgumentParser();p.add_argument('--output-root',required=True,type=Path);args=p.parse_args()
 out=args.output_root.resolve();out.mkdir(parents=True,exist_ok=False)
 jobs=[];state=dict(status='running',devices=list(DEVICES),plan=PLAN,jobs=jobs,started_at=time.time())
 write(out/'sweep_status.json',state)
 for arm,batch,batch_prefill in PLAN:
  label=f'n4_b{batch}'+('_batch_prefill' if batch_prefill else '')
  while True:
   reports={str(d):subprocess.check_output(['npu-smi','info','-t','proc-mem','-i',str(d),'-c','0'],text=True) for d in DEVICES}
   if all('No process' in v for v in reports.values()):break
   state.update(waiting_for_idle=True,device_reports=reports);write(out/'sweep_status.json',state);time.sleep(15)
  state.update(waiting_for_idle=False)
  command=['bash',str(ROOT/f'run_{arm}.sh'),'--devices',','.join(map(str,DEVICES)),
           '--batch-size',str(batch),'--output-root',str(out/label)]
  if batch_prefill:command.append('--batch-prefill')
  job=dict(arm=arm,batch_size=batch,batch_prefill=batch_prefill,label=label,command=command,
           started_at=time.time(),status='running')
  with (out/f'{label}_{arm}_console.log').open('w') as handle:
   process=subprocess.Popen(command,cwd=ROOT.parent,stdout=handle,stderr=subprocess.STDOUT)
   job['pid']=process.pid;jobs.append(job);state['current']=label+'/'+arm;write(out/'sweep_status.json',state)
   returncode=process.wait()
  job.update(returncode=returncode,finished_at=time.time(),status='complete' if returncode==0 else 'failed')
  if returncode:
   state.update(status='failed');write(out/'sweep_status.json',state);raise SystemExit(returncode)
  home=out/label/arm;directory=Path(json.loads((home/'latest_completed.json').read_text())['directory'])
  result=json.loads((directory/'result.json').read_text());execution=json.loads((directory/'execution.json').read_text())
  assert result['documents']==105 and result['generations']==210 and not execution['resume']
  job.update(directory=str(directory),inference_wall_seconds=execution['inference_wall_seconds'],
             elapsed_including_scoring_seconds=job['finished_at']-job['started_at'])
  write(out/'sweep_status.json',state)
 state.update(status='complete',finished_at=time.time(),current=None);write(out/'sweep_status.json',state)
 print(json.dumps(state,ensure_ascii=False))

if __name__=='__main__':main()
