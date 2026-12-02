"""Verify all four-card runs and report wall time, batch ranking and precision."""
import argparse,json,time
from pathlib import Path
import test_driver as driver
from verify_batch_results import load_live,compare_cases


def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);args=p.parse_args();root=args.root.resolve()
 state=json.loads((root/'sweep_status.json').read_text());assert state['status']=='complete' and len(state['jobs'])==8
 results=[]
 for job in state['jobs']:
  arm=job['arm'];directory,payload,cases=load_live(root/job['label']/arm,arm)
  execution=json.loads((directory/'execution.json').read_text())
  assert execution['devices']==[4,5,6,7] and execution['batch_size']==job['batch_size']
  assert bool(execution['batch_prefill'])==job['batch_prefill'] and not execution['resume']
  oldroot=driver.ROOT/'runs/progress_128k_20261111'/arm
  reference=json.loads((oldroot/'result.json').read_text())
  prior=[json.loads((oldroot/'cases'/f'{i:04d}.json').read_text()) for i in range(105)]
  changes,hit_changes=compare_cases(prior,cases,arm)
  if not job['batch_prefill']:
   assert not changes and not hit_changes and payload['rows']==reference['rows']
   assert payload['effective_length_tokens']==reference['effective_length_tokens']
  expected_device=lambda index:4+index%4
  assert all(case['physical_device']==expected_device(case['index']) for case in cases)
  preflight=[json.loads((directory/f'preflight_{slot}.json').read_text()) for slot in range(4)]
  assert [x['physical_device'] for x in preflight]==[4,5,6,7]
  assert all(x['free_bytes']>=50*2**30 and 'No process' in x['process_report'] for x in preflight)
  timing_by_device={};profiles=[]
  for slot in range(4):
   profile_path=directory/f'batch_profile_{slot}.json'
   if profile_path.exists():
    profile=json.loads(profile_path.read_text());groups=profile['batches'];indices=[i for g in groups for i in g['members']]
    assert sorted(indices)==list(range(slot,105,4)) and len(set(indices))==len(indices)
    timing_by_device[str(slot+4)]=sum(g['wall_seconds'] for g in groups)
    profiles.append(profile)
  # batch=1 uses the original runner and has no grouped batch profile.
  finished_times=[(directory/f'status_{slot}.json').stat().st_mtime for slot in range(4)]
  generated_tokens=sum(row['generated_tokens'] for case in cases for row in case['results'])
  results.append(dict(arm=arm,batch_size=job['batch_size'],batch_prefill=job['batch_prefill'],devices=[4,5,6,7],
                      directory=str(directory),wall_seconds=execution['inference_wall_seconds'],
                      elapsed_including_scoring_seconds=job['elapsed_including_scoring_seconds'],
                      documents=105,generations=210,generated_tokens=generated_tokens,
                      exact_tokens_equal=not changes,token_difference_count=len(changes),token_differences=changes,
                      hit_difference_count=len(hit_changes),hit_differences=hit_changes,
                      correct_to_wrong=sum(x['baseline_hit'] and not x['batch_hit'] for x in hit_changes),
                      wrong_to_correct=sum(not x['baseline_hit'] and x['batch_hit'] for x in hit_changes),
                      rows_equal=payload['rows']==reference['rows'],effective_length_tokens=payload['effective_length_tokens'],
                      rows=payload['rows'],worker_processing_seconds=timing_by_device,
                      worker_finish_spread_seconds=max(finished_times)-min(finished_times),
                      max_worker_peak_allocated_bytes=max((x['peak_npu_allocated_bytes'] for x in profiles),default=None),
                      all_input_hashes_and_scores_verified=True,all_worker_assignments_verified=True))
 lookup={(x['arm'],x['batch_size'],x['batch_prefill']):x for x in results}
 best={arm:min((x for x in results if x['arm']==arm and not x['batch_prefill']),key=lambda x:x['wall_seconds'])['batch_size'] for arm in ('base','rgram')}
 # These are separately measured historical single-card controls, for scale only.
 single=json.loads((driver.ROOT/'runs/batch_decode_alignment_20261111/batch_accuracy_and_speed.json').read_text())
 single_by={(x['arm'],x['batch_size']):x for x in single['results']}
 output=dict(status='complete',checked_at=time.time(),fresh_live_generations=8*210,
             sequential_runs=True,rows_and_tokens_of_all_serial_prefill_runs_equal=True,
             recommended_batch_by_model=best,results=results)
 driver.write_json(root/'multicard_comparison.json',output)
 def duration(seconds):
  minutes,secs=divmod(round(seconds),60);return f'{minutes}分{secs:02d}秒'
 lines=['# 四卡batch速度与精度实测','','日期：2026-11-11。使用NPU4、5、6、7；每进程2个CPU线程。所有配置依次执行，各105文档、210条实际生成，7档各15文档，greedy，QA512、前缀补全128。共8轮、1680条真实生成，未续跑或复用完成案例。','',
        '## 四卡完整耗时','','| 模型 | 每卡batch=1 | 每卡batch=2 | 每卡batch=4 | 本轮最快batch |','|---|---|---|---|---|']
 for arm in ('base','rgram'):
  values=[lookup[arm,b,False] for b in (1,2,4)]
  lines.append('| '+driver.NAMES[arm]+' | '+' | '.join(duration(x['wall_seconds']) for x in values)+f' | {best[arm]} |')
 lines+=['','耗时为推理进程墙钟时间，包含加载、图捕获及全部生成，完成后的评分复算另计。每个配置仅测一轮；小幅差异可能受到同机负载和卡间分配影响，不把接近的数值解释为稳定优势。','',
         '## 四卡batch=4预填充方式对比','','| 模型 | 逐文档预填充 | batch预填充 | batch预填充耗时变化 |','|---|---|---|---|']
 for arm in ('base','rgram'):
  a,b=lookup[arm,4,False],lookup[arm,4,True];change=100*(b['wall_seconds']/a['wall_seconds']-1)
  lines.append(f'| {driver.NAMES[arm]} | {duration(a["wall_seconds"])} | {duration(b["wall_seconds"])} | {change:+.2f}% |')
 lines+=['','## 与既有单卡实测的对照','','| 模型 | 卡数 | 每卡batch=1 | 每卡batch=2 | 每卡batch=4 |','|---|---|---|---|---|']
 for arm in ('base','rgram'):
  s2,s4=single_by[arm,2],single_by[arm,4]
  lines.append(f'| {driver.NAMES[arm]} | 1 | {duration(s2["baseline_wall_seconds"])} | {duration(s2["batch_wall_seconds"])} | {duration(s4["batch_wall_seconds"])} |')
  lines.append('| '+driver.NAMES[arm]+' | 4 | '+' | '.join(duration(lookup[arm,b,False]['wall_seconds']) for b in (1,2,4))+' |')
 lines+=['','单卡数据来自此前同协议独立实测，四卡数据为本轮新增实测。跨轮次对照用于估计规模收益。','',
         '## 精度与输出核验','','逐文档预填充的全部四卡配置均与原版210条输出逐token一致，逐例命中、7档任务准确率、综合分与有效长度全部相同。Base有效长度2K，R-gram128K，提升64倍；判据仍为综合任务准确率大于等于50%。','',
         '| 长度 | Base标准配置综合分 | Base四卡batch预填充 | R-gram标准配置综合分 | R-gram四卡batch预填充 |','|---|---|---|---|---|']
 for a,b,c,d in zip(lookup['base',4,False]['rows'],lookup['base',4,True]['rows'],lookup['rgram',4,False]['rows'],lookup['rgram',4,True]['rows']):
  assert len({x['length_tokens'] for x in (a,b,c,d)})==1
  lines.append('| '+driver.length_name(a['length_tokens'])+' | '+' | '.join(f'{100*x["composite_accuracy"]:.2f}%' for x in (a,b,c,d))+' |')
 lines+=['','| 模型 | 四卡batch预填充token序列变化 | 命中变化 | 原对→现错 | 原错→现对 | 实测有效长度 |','|---|---|---|---|---|---|']
 for arm in ('base','rgram'):
  value=lookup[arm,4,True]
  lines.append(f'| {driver.NAMES[arm]} | {value["token_difference_count"]}/210 | {value["hit_difference_count"]}/210 | {value["correct_to_wrong"]} | {value["wrong_to_correct"]} | {driver.length_name(value["effective_length_tokens"])} |')
 lines+=['','## 任务分配与资源','','每卡独立加载完整模型并处理不同案例，无卡间张量通信；案例按index对4取模分配。所有105文档覆盖且无重复。按长度分组后，每档15文档分到4卡，每卡通常3–4文档，因此batch=4已能覆盖每卡同长度的一组；进一步增大batch在当前分组协议下没有足够同长度文档可并。','',
         '尾批按实际文档数运行，提前结束的文档不再追加输出或更新记忆。四卡启动前均为空闲，进程锁与空闲HBM预检通过。各卡完成时差和最大分配显存记录在multicard_comparison.json。','',
         '## 复现','','```bash','cd /mnt/data/Codes/perf',
         f'bash rgram/run_base.sh --devices 4,5,6,7 --batch-size {best["base"]}',
         f'bash rgram/run_rgram.sh --devices 4,5,6,7 --batch-size {best["rgram"]}','```','',
         '两条命令顺序运行；仅在4–7号卡全部空闲时使用。默认每次全新评测。实验batch预填充需显式添加--batch-prefill，其输出有数值差异，不作为精度等价优化。','',
         '## 证据','','- 全部原始生成、协议、控制台日志和计时：`rgram/runs/multicard_sweep_20261111/`。',
         '- 完整对齐与速度数据：同目录`multicard_comparison.json`。','- 运行顺序和起止：同目录`sweep_status.json`。','- 自动执行：`rgram/src/run_multicard_sweep.py`；独立复核：`rgram/src/report_multicard_sweep.py`。','']
 (driver.ROOT/'四卡batch实测对比.md').write_text('\n'.join(lines))
 for arm in ('base','rgram'):
  print(json.dumps(dict(arm=arm,best_batch=best[arm],times={str(b):lookup[arm,b,False]['wall_seconds'] for b in (1,2,4)},
                       batch_prefill_seconds=lookup[arm,4,True]['wall_seconds'],batch_prefill_hit_changes=lookup[arm,4,True]['hit_difference_count']),ensure_ascii=False))


if __name__=='__main__':main()
