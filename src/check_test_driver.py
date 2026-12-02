"""Guard checks for incomplete evidence, strict threshold, and incompatible paired protocols."""
import importlib.util,json,sys,tempfile,copy
from pathlib import Path
root=Path('/mnt/data/Codes/perf/rgram');sys.path.insert(0,str(root/'src'))
spec=importlib.util.spec_from_file_location('test_driver',root/'src/test_driver.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
m=json.loads((root/'manifest.json').read_text());case=json.loads((root/'cases/0000.json').read_text())
tok=d.TRIE_TOKENIZER(str(root/'src/rwkv_vocab_v20230424.txt'))
with tempfile.TemporaryDirectory(prefix='rgram_script_guards_') as t:
 p=Path(t);(p/'cases').mkdir();fixture=copy.deepcopy(m);fixture['cases']=[m['cases'][0]]
 case['index']=0;case['spec']=fixture['cases'][0];case['results']=[z for z in case['results'] if z['arm']=='base']
 for z in case['results']:
  text=case['secret'] if z['mode']=='qa' else '000000';ids=tok.encode(text)+[0]
  z.update(generated_ids=ids,generated_text=text,generated_tokens=len(ids),final_hit=z['mode']=='qa')
 (p/'cases/0000.json').write_text(json.dumps(case))
 rows,effective,_=d.analyze(p,'base',fixture)
 assert rows[0]['composite_accuracy']==.5 and rows[0]['passed'] and effective==fixture['cases'][0]['length']
 case['results']=case['results'][:1];(p/'cases/0000.json').write_text(json.dumps(case))
 try:d.analyze(p,'base',fixture)
 except ValueError:pass
 else:raise AssertionError('Incomplete task pair incorrectly accepted')
 peer=copy.deepcopy(json.loads((root/'runs/output_review_20261111/rgram/result.json').read_text()))
 peer['protocol_sha256']='different';d.write_json(p/'result.json',peer)
 current=json.loads((root/'runs/output_review_20261111/base/result.json').read_text())
 try:d.compare(current,p,p,lambda x:None)
 except ValueError as e:assert '协议不同' in str(e)
 else:raise AssertionError('Mismatched protocol accepted')
print(json.dumps({'status':'complete','exactly_50_percent_passes':True,'incomplete_task_pair_rejected':True,'different_protocol_comparison_rejected':True},ensure_ascii=False))
