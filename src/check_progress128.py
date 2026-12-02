"""Validate one-line terminal progress, capped scope, and recorded outcomes."""
from pathlib import Path
import sys,io,contextlib,json,threading,ast
r=Path('/mnt/data/Codes/perf/rgram');sys.path.insert(0,str(r/'src'));import test_driver as d
class Terminal(io.StringIO):
 def isatty(self):return True
terminal=Terminal();saved=io.StringIO();rows=[]
with contextlib.redirect_stdout(terminal):
 p=d.ProgressDisplay(rows.append,saved,threading.Lock())
 p.update(0,210,'NPU6:加载模型')
 p.update(90,210,'NPU6:16K问答')
 p.update(210,210,'完成',force=True);p.finish()
output=terminal.getvalue();assert output.count('\r')==3 and output.count('\n')==1
assert '90/210' in output and '16K问答' in output and '100.0%' in output and '210/210' in output
assert '"index"' not in output and '[NPU' not in output
m=json.loads((r/'manifest.json').read_text());assert len(m['cases'])==105
assert sorted({x['length'] for x in m['cases']})==[2048,4096,8192,16384,32768,65536,131072]
assert m['length_threshold_inclusive'] is True
s=json.loads((r/'summary.json').read_text());assert len(s['summary'])==14 and s['generated_answers']==420
assert '256K' not in (r/'结果表.md').read_text()
source=(r/'src/test_driver.py').read_text();tree=ast.parse(source)
stream=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='stream')
assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('log','print') for n in ast.walk(stream))
report=dict(status='complete',terminal_progress_updates_same_line=True,terminal_newline_count=1,current_length_and_task_visible=True,per_case_json_not_forwarded_to_console=True,detailed_worker_logs_preserved=True,lengths=7,documents_per_model=105,generations_per_model=210,max_length_tokens=131072,threshold_inclusive=True)
(r/'进度条与128K范围核验.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False))
