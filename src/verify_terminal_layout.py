from pathlib import Path
import sys,json,unicodedata,hashlib,tempfile
r=Path('/mnt/data/Codes/perf/rgram');root=r.parent;sys.path.insert(0,str(r/'src'));import test_driver as d
run=r/'runs/progress_128k_20261111';out=r/'runs/terminal_layout_20261111';data={a:json.loads((run/a/'result.json').read_text()) for a in ('base','rgram')}
def width(s):return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in ('W','F') else 1 for c in s)
for arm,m in data.items():
 text=d.terminal_report(arm,m['rows'],m['effective_length_tokens']);lines=[l for l in text.splitlines() if l.startswith(('┌','│','├','└'))]
 assert len({width(l) for l in lines})==1
 assert len([l for l in lines if l.startswith('│')])==8
 assert '# ' not in text and '**' not in text and '|---' not in text and '256K' not in text
 assert '>= 50%' in text
 source=Path(m['source_directory']);manifest=json.loads((source/'manifest.json').read_text())
 # Test the actual reporting path as well as the standalone renderer.
 with tempfile.TemporaryDirectory(prefix='terminal_report_') as tmp:
  messages=[];actual=d.report(Path(tmp),source,arm,manifest,m['mode'],'layout_check',messages.append)
  assert actual['rows']==m['rows'] and actual['effective_length_tokens']==m['effective_length_tokens']
  assert (Path(tmp)/'准确率与有效长度.txt').read_text()==text+'\n'
  assert (Path(tmp)/'准确率与有效长度.md').exists()
  console='\n'.join(messages);assert '# ' not in console and '**' not in console and '|---' not in console
comp=d.terminal_comparison(data['base'],data['rgram']);assert '2K -> 128K' in comp and '64 倍' in comp
# An empty passing set must render as a missing effective length, never zero/division failure.
assert '无已测档位通过' in d.terminal_comparison(dict(effective_length_tokens=None),dict(effective_length_tokens=131072))
# Mixed Chinese/ASCII/numerals plus combining accents remain aligned.
table=d.terminal_table(['中文','ASCII'],[['混排128K','e\u0301'],['问答','100.00%']]);assert len({width(l) for l in table.splitlines()})==1
before=json.loads(Path('/tmp/rgram_terminal_backup_guard.json').read_text());now={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'backups').rglob('*') if p.is_file()};assert before==now
report=dict(status='complete',terminal_markdown_removed=True,chinese_display_width_alignment_verified=True,live_reporting_path_verified_from_existing_raw_generations=True,markdown_and_csv_files_retained=True,threshold_unchanged='>=50%',lengths=7,max_length_tokens=131072,base_effective_length_tokens=2048,rgram_effective_length_tokens=131072,ratio=64,new_inference_performed=False,backup_hashes_unchanged=True)
(out/'终端排版核验.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
for name in ('README.md','两个测试脚本使用说明.md'):
 p=r/name;s=p.read_text();s=s.replace('完成后打印准确率表、判定标准和有效长度；','完成后打印适合终端的中文对齐边框表、判定标准和有效长度；');s=s.replace('同名CSV和`result.json`','同名TXT、CSV和`result.json`');s=s.replace('`最终对比.md`和`最终对比.json`','`最终对比.txt`、`最终对比.md`和`最终对比.json`');p.write_text(s)
p=root/'todolist.md';s=p.read_text();key='- [ ] 以七档实际评测数据验证两模型表格和最终对比排版、中文对齐与判定数值，更新说明和校验清单。';assert key in s;s=s.replace(key,key.replace('[ ]','[x]'),1);s+='\n- 2026-11-11：步骤17完成。终端输出使用Unicode边框和中文显示宽度对齐，去掉Markdown标题、分隔行和加粗符号；保留进度条。实际报告路径及两模型七档实测数据排版核验通过，新增TXT输出，MD/CSV/JSON保留。有效长度2K→128K、64倍与≥50%判据不变；此次仅调整显示，未新增推理，备份未修改。\n';p.write_text(s)
items=[]
for p in sorted(r.rglob('*')):
 if not p.is_file() or p==r/'MANIFEST.sha256' or '__pycache__' in p.parts or p.suffix in ('.pyc','.lock'):continue
 items.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(r)))
(r/'MANIFEST.sha256').write_text('\n'.join(items)+'\n')
paths=[root/'项目指标.md',root/'第三方测试大纲.md',root/'todolist.md',r/'MANIFEST.sha256'];(root/'R-gram交付清单.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(root))+'\n' for p in paths))
print(json.dumps(report,ensure_ascii=False))
