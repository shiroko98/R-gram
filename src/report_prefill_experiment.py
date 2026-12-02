"""Compare live serial/batched document prefill with fixed batch=4 decoding."""
import argparse,hashlib,json,time,tempfile
from pathlib import Path
import test_driver as driver
from verify_batch_results import compare_cases,load_live


def profile(directory):
    parts=[json.loads(path.read_text()) for path in directory.glob('batch_profile_*.json')]
    assert len(parts)==1,'Single-card experiments required'
    data=parts[0];groups=data['batches']
    assert sum(len(group['members']) for group in groups)==105
    assert len({i for g in groups for i in g['members']})==105
    lengths={}
    for group in groups:
        value=lengths.setdefault(str(group['length']),dict(documents=0,prefill_wall_seconds=0.0))
        value['documents']+=len(group['members']);value['prefill_wall_seconds']+=group['prefill_wall_seconds']
    return dict(document_prefill_wall_seconds=sum(group['prefill_wall_seconds'] for group in groups),
                batch_processing_wall_seconds=sum(group['wall_seconds'] for group in groups),
                by_length=lengths,
                peak_npu_allocated_bytes=data['peak_npu_allocated_bytes'],
                peak_npu_reserved_bytes=data['peak_npu_reserved_bytes'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True,type=Path);args=parser.parse_args()
    root=args.root.resolve();results=[]
    for arm in ('base','rgram'):
        serial_dir,serial,serial_cases=load_live(root/'serial_prefill'/arm,arm)
        batch_dir,batch,batch_cases=load_live(root/'batch_prefill'/arm,arm)
        sp=dict(serial['protocol']);bp=dict(batch['protocol']);assert bp.pop('batch_prefill') is True
        assert sp==bp
        # Automatic final comparisons must never silently pair the two modes.
        with tempfile.TemporaryDirectory() as tmp:
            peer=driver.completed_output(root/'serial_prefill'/('rgram' if arm=='base' else 'base'))
            try:driver.compare(batch,peer,Path(tmp),lambda message:None)
            except ValueError as exc:assert '协议不同' in str(exc)
            else:raise AssertionError('Mixed prefill protocols were accepted')
        sm=json.loads((serial_dir/'manifest.json').read_text());bm=json.loads((batch_dir/'manifest.json').read_text())
        assert not sm.get('batch_prefill',False) and bm['batch_prefill']
        historical=driver.ROOT/'runs/progress_128k_20261111'/arm
        hist=[json.loads((historical/'cases'/f'{i:04d}.json').read_text()) for i in range(105)]
        unchanged,hist_hits=compare_cases(hist,serial_cases,arm)
        assert not unchanged and not hist_hits,'Serial prefill baseline has changed'
        changes,hit_changes=compare_cases(serial_cases,batch_cases,arm)
        se=json.loads((serial_dir/'execution.json').read_text());be=json.loads((batch_dir/'execution.json').read_text())
        assert not se['resume'] and not be['resume'] and se['batch_size']==be['batch_size']==4
        assert not se['batch_prefill'] and be['batch_prefill']
        for c in batch_cases:assert c['batch_prefill'] is True
        rows=[]
        for left,right in zip(serial['rows'],batch['rows']):
            assert left['length_tokens']==right['length_tokens']
            rows.append(dict(length_tokens=left['length_tokens'],serial=left,batch=right,
                             composite_delta_percentage_points=100*(right['composite_accuracy']-left['composite_accuracy'])))
        serial_profile=profile(serial_dir);batch_profile=profile(batch_dir)
        token_total=lambda cases:sum(row['generated_tokens'] for case in cases for row in case['results'] if row['arm']==arm)
        result=dict(arm=arm,batch_size=4,serial_directory=str(serial_dir),batch_directory=str(batch_dir),
                    documents=105,generations=210,inputs_and_scoring_identical=True,
                    serial_matches_historical_tokens=True,
                    serial_wall_seconds=se['inference_wall_seconds'],batch_wall_seconds=be['inference_wall_seconds'],
                    speedup=se['inference_wall_seconds']/be['inference_wall_seconds'],
                    total_time_reduction_percent=100*(1-be['inference_wall_seconds']/se['inference_wall_seconds']),
                    serial_profile=serial_profile,batch_profile=batch_profile,
                    serial_generated_tokens=token_total(serial_cases),batch_generated_tokens=token_total(batch_cases),
                    prefill_speedup=serial_profile['document_prefill_wall_seconds']/batch_profile['document_prefill_wall_seconds'],
                    token_difference_count=len(changes),token_differences=changes,
                    hit_difference_count=len(hit_changes),hit_differences=hit_changes,
                    correct_to_wrong=sum(c['baseline_hit'] and not c['batch_hit'] for c in hit_changes),
                    wrong_to_correct=sum(not c['baseline_hit'] and c['batch_hit'] for c in hit_changes),
                    serial_effective_length_tokens=serial['effective_length_tokens'],
                    batch_effective_length_tokens=batch['effective_length_tokens'],rows=rows)
        results.append(result)
    output=dict(status='complete',checked_at=time.time(),all_four_runs_live_and_complete=True,results=results)
    driver.write_json(root/'batch_prefill_comparison.json',output)
    def duration(value):
        minutes,seconds=divmod(round(value),60);return f'{minutes}分{seconds:02d}秒'
    def length(value):return driver.length_name(value)
    text=['# batch预填充实测对比','','日期：2026-11-11。每组单卡batch=4、每进程2个CPU线程、七档各15文档，105文档、210生成。两模型两种预填充方式共840条真实生成，未读取旧案例续跑。','',
          '比较范围为文档预填充。解码均为batch=4；查询后缀仍逐文档处理原始token，避免不同查询长度引入填充。R-gram的SAM仍为每文档独立的CPU状态。','',
          '## 完整评测速度','','| 模型 | 逐文档预填充 | batch预填充 | 加速比 | 总耗时降低 |','|---|---|---|---|---|']
    for item in results:
        text.append(f'| {driver.NAMES[item["arm"]]} | {duration(item["serial_wall_seconds"])} | {duration(item["batch_wall_seconds"])} | {item["speedup"]:.2f}倍 | {item["total_time_reduction_percent"]:.2f}% |')
    text+=['','总耗时为本轮实际推理进程墙钟时间，包括模型加载与图捕获，不含完成后的评分复算。每种配置只实测一轮，不同卡和同机负载会影响速度；输出变化也可能改变实际生成token数，不能把全部耗时差异归因于预填充算子。','',
           '| 模型 | 逐文档预填充阶段 | batch预填充阶段 | 预填充阶段加速比 |','|---|---|---|---|']
    for item in results:
        text.append(f'| {driver.NAMES[item["arm"]]} | {item["serial_profile"]["document_prefill_wall_seconds"]:.2f}秒 | {item["batch_profile"]["document_prefill_wall_seconds"]:.2f}秒 | {item["prefill_speedup"]:.2f}倍 |')
    text+=['','文档预填充阶段按batch记录去重后相加，未重复统计共享batch耗时。','',
           '## 综合任务准确率','','| 长度 | Base原版 | Base batch预填充 | R-gram原版 | R-gram batch预填充 |','|---|---|---|---|---|']
    for b,q in zip(results[0]['rows'],results[1]['rows']):
        assert b['length_tokens']==q['length_tokens']
        text.append(f'| {length(b["length_tokens"])} | {100*b["serial"]["composite_accuracy"]:.2f}% | {100*b["batch"]["composite_accuracy"]:.2f}% | {100*q["serial"]["composite_accuracy"]:.2f}% | {100*q["batch"]["composite_accuracy"]:.2f}% |')
    text+=['','## 分任务准确率','','| 模型 | 长度 | 原QA | batch QA | 原补全 | batch补全 |','|---|---|---|---|---|']
    for item in results:
        for row in item['rows']:
            a,b=row['serial'],row['batch']
            text.append(f'| {driver.NAMES[item["arm"]]} | {length(row["length_tokens"])} | {a["qa_correct"]}/15 | {b["qa_correct"]}/15 | {a["prefix_correct"]}/15 | {b["prefix_correct"]}/15 |')
    text+=['','## 输出与有效长度','','| 模型 | 输出token序列变化 | 命中变化 | 原对→现错 | 原错→现对 | 原有效长度 | batch有效长度 |','|---|---|---|---|---|---|---|']
    for item in results:
        text.append(f'| {driver.NAMES[item["arm"]]} | {item["token_difference_count"]}/210 | {item["hit_difference_count"]}/210 | {item["correct_to_wrong"]} | {item["wrong_to_correct"]} | {length(item["serial_effective_length_tokens"])} | {length(item["batch_effective_length_tokens"])} |')
    text+=['','| 模型 | 原总生成token数 | batch预填充总生成token数 |','|---|---|---|']
    for item in results:
        text.append(f'| {driver.NAMES[item["arm"]]} | {item["serial_generated_tokens"]} | {item["batch_generated_tokens"]} |')
    text+=['','判定仍为综合任务准确率大于等于50%的最大已测长度；无单调性假设。所有输入hash、种子、位置、答案与输出预算一致，评分均从原始生成token重新计算。','',
           '## 使用方式','','默认保留逐文档预填充，只有显式添加`--batch-prefill`才启用实验路径：','','```bash','cd /mnt/data/Codes/perf',
           'bash rgram/run_base.sh --device 6 --batch-size 4 --batch-prefill',
           'bash rgram/run_rgram.sh --device 6 --batch-size 4 --batch-prefill','```','',
           '该选项会改变BF16数值和部分greedy输出，不能当作逐token等价优化。不同预填充方式的运行协议分别记录；续跑和自动最终对比拒绝混合两种方式。默认保存于`rgram/runs/batch_prefill_128k/`，与常规评测目录分开。正式主表、项目指标及测试大纲的原实测结果保持原样。','',
           '## 证据','','- 本轮四组原始实测及控制台：`rgram/runs/batch_prefill_comparison_20261111/`。',
           '- 逐例差异、每档任务计数和精度、分阶段耗时：同目录`batch_prefill_comparison.json`。',
           '- 逐文档预填充对照与修改前版逐token完全一致。',
           '- 默认路径、显式batch预填充、分块状态、尾批、无填充、续跑协议隔离等回归测试通过。','']
    (driver.ROOT/'batch预填充实测对比.md').write_text('\n'.join(text))
    for item in results:
        print(json.dumps({key:value for key,value in item.items() if key not in ('rows','token_differences','hit_differences')},ensure_ascii=False))


if __name__=='__main__':main()
