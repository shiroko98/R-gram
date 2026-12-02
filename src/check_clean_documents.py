"""Validate template structure, indicator preservation, case coverage and read-only backups."""
from pathlib import Path
import json,re,hashlib,subprocess
root=Path('/mnt/data/Codes/perf');out=root/'rgram';m=(root/'项目指标.md').read_text();o=(root/'第三方测试大纲.md').read_text()
expected=['1 测试依据','2 测试性质','3 测试目的','4 测试时间和地点','5 测试对象及环境','6 测试内容、方法及要求','7 测试暂停、恢复与终止','8 测试组织及任务分工','9 测试保障','10 附件']
assert re.findall(r'^## (\d+ .+)$',o,re.M)==expected
assert re.findall(r'^### (10\.[0-9]+ .+)$',o,re.M)==['10.1 术语和缩略语','10.2 测试用例']
original=json.loads((out/'archives/before_64k_promotion/PRE_PROMOTION.sha256.json').read_text())
# Earlier preserved source is read only; no writes go to any backup or archive directory.
oldm=(out/'archives/before_64k_promotion/项目指标.md').read_text()
for n in range(1,5):
 p=re.search(r'### 指标 '+str(n)+r'[^\n]*\n\n([^\n]+)',oldm).group(1)
 assert p in m and p in o
cases=re.findall(r'\| 用例编号 \| ([A-Z0-9-]+) \|',o)
assert len(cases)==25 and len(set(cases))==25
assert len(re.findall(r'^\| 序号 \| 测试步骤 \| 预期结果 \| 评价准则 \| 实测结果 \| 是否通过 \| 关联问题编号 \|$',o,re.M))==25
assert len(re.findall(r'^\| 测试人员 \| 待填 \| 监督人员 \| 待填 \|$',o,re.M))==25
for phrase in ['大于等于50%','128K','5e-4','0.001','0.0006','0.04','0.00001','1.5×目标','0.005','10个百分点','15个百分点','15%','25%','至少2次','30个百分点','2倍','≥50%','≥80%','严格>10%','≥10','LoRA绝对退化门槛']:
 assert phrase in o or phrase in m,phrase
assert '131072' not in m or '128K' in m
assert '56.67%' in m and 'Base有效长度为2K' in m and 'R-gram有效长度为128K' in m
# Check tables are valid despite literal pipes inside fixed instruction text.
for name,s in [('metrics',m),('outline',o)]:
 width=None;code=False
 for l in s.splitlines():
  if l.startswith('```'):code=not code;continue
  if code:continue
  if l.startswith('|'):
   cells=re.split(r'(?<!\\)\|',l)
   if width is None:width=len(cells)
   assert len(cells)==width,(name,l)
  else:width=None
for block in re.findall(r'```bash\n(.*?)```',o,re.S):subprocess.run(['bash','-n'],input=block,text=True,check=True)
for p in ['rgram/run_base.sh','rgram/run_rgram.sh','third_party_test/tools/verify_a_metrics.sh','third_party_test/tools/verify_b_metrics.sh','project_b_state_tuning_lora/scripts/multi_forget.py','project_b_state_tuning_lora/scripts/verify_i3_3_cpu_offload.py']:
 assert (root/p).exists(),p
before=json.loads(Path('/tmp/rgram_backups_readonly_guard.json').read_text());now={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'backups').rglob('*') if p.is_file()}
assert before==now,'Backup file changed'
report=json.loads((out/'文档精简核验.json').read_text());report.update(current_outline_lines=len(o.splitlines()),current_metric_lines=len(m.splitlines()),active_rgram_documents=105,active_rgram_maximum_length=131072,status='complete',backup_files_verified=len(now),backup_hashes_unchanged=True,template_headings_verified=True,all_25_case_tables_valid=True,all_document_shell_blocks_syntax_valid=True,key_thresholds_verified=True,script_paths_verified=True)
(out/'文档精简核验.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='item_case_mapping'},ensure_ascii=False,indent=2))
