from pathlib import Path
import sys,json,tempfile,hashlib,subprocess,ast,warnings
root=Path('/mnt/data/Codes/perf');r=root/'rgram';sys.path.insert(0,str(r/'src'))
import test_driver as d
m=json.loads((r/'manifest.json').read_text());messages=[]
with tempfile.TemporaryDirectory(prefix='rgram_output_check_') as tmp:
 p=Path(tmp)
 payload=d.report(p,r,'base',m,'archive_rescore','output_check',messages.append)
 d.compare(payload,p/'missing_peer',p,messages.append)
 output='\n'.join(messages)
 for phrase in ('运行方式：','中间日志：','[进度]','[阶段准确率]','最终对比待另一模型完成','不推断未测长度','恰好50%不通过'):
  assert phrase not in output,phrase
 assert '大于等于50%' in output
 assert payload['protocol']['length_threshold_inclusive'] is True
 # Different criterion must change the pairing fingerprint.
 strict=dict(payload['protocol'],length_threshold_inclusive=False)
 assert d.fingerprint(strict)!=payload['protocol_sha256']
# Worker status updates stay in status JSON and do not print progress.
tree=ast.parse((r/'src/evaluate_npu.py').read_text())
status=next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name=='status')
assert not any(isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='print' for node in ast.walk(status))
# Exercise the exact warning filter without importing/allocating an NPU model.
tree=ast.parse((r/'src/npu_runtime.py').read_text())
call=next(n for n in tree.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='filterwarnings')
with warnings.catch_warnings(record=True) as captured:
 warnings.simplefilter('always')
 exec(compile(ast.Module(body=[call],type_ignores=[]),'warning_filter','exec'),{'warnings':warnings})
 warnings.warn('Cannot create tensor with interal format while allow_internel_format=False, tensor will be created with base format.',UserWarning)
 warnings.warn('unrelated diagnostic must remain visible',UserWarning)
 assert len(captured)==1 and 'unrelated diagnostic' in str(captured[0].message)
# Preserve historical raw case content and all pre-existing backups.
before=json.loads(Path('/tmp/rgram_output_backup_guard.json').read_text());now={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'backups').rglob('*') if p.is_file()};assert before==now
main=json.loads((r/'summary.json').read_text());assert main['length_threshold_inclusive'] and main['maximum_length_composite_ge_50']=={'base':2048,'rgram':131072}
for arm in ('base','rgram'):
 s=(r/'runs/output_review_20261111'/arm/'test.log').read_text()
 for phrase in ('运行方式：','[进度]','[阶段准确率]','不推断未测长度','最终对比待另一模型完成'):assert phrase not in s,phrase
report=dict(status='complete',criterion='composite_accuracy >= 0.5',removed_messages_verified=True,missing_peer_silent=True,worker_status_json_preserved=True,specific_warning_suppressed=True,other_warnings_preserved=True,paired_protocol_includes_threshold=True,base_effective_length_tokens=2048,rgram_effective_length_tokens=131072,ratio=64,backup_hashes_unchanged=True,backup_files_verified=len(now),verification_mode='raw-generation rescore and output checks; no new inference')
(r/'输出精简与50%边界核验.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False))
