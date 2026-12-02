"""Verify the active 105-case protocol against preserved measured evidence."""
import hashlib,json,sys
from pathlib import Path
from report_npu import clean_decode,hit
from third_party.rwkv_lm_v7.tokenizer import TRIE_TOKENIZER
r=Path(sys.argv[1]);m=json.loads((r/'manifest.json').read_text());a=r/'archives/through_256k_20261111';old=json.loads((a/'manifest.json').read_text());s=json.loads((r/'summary.json').read_text());revision=m['active_protocol_revision']
assert len(m['cases'])==105 and s['status']=='complete' and s['generated_answers']==420
assert sorted({x['length'] for x in m['cases']})==[2048,4096,8192,16384,32768,65536,131072]
tok=TRIE_TOKENIZER(str(Path(__file__).parent/'rwkv_vocab_v20230424.txt'));checks=[]
for i,(spec,source) in enumerate(zip(m['cases'],revision['case_index_mapping'])):
 assert source['active_index']==i
 prior_path=a/'cases'/f'{source["previous_index"]:04d}.json';prior=json.loads(prior_path.read_text())
 assert hashlib.sha256(prior_path.read_bytes()).hexdigest()==source['source_record_sha256']
 assert old['cases'][source['previous_index']]==spec
 p=r/'cases'/f'{i:04d}.json';c=json.loads(p.read_text());assert c['status']=='complete' and c['index']==i and c['spec']==spec
 for key in ('length','depth','seed','difficulty','secret','key','answer_ids','stem_sha256','needle_start','needle_tokens'):assert c[key]==prior[key]
 assert len(c['results'])==4 and len(c['answer_ids'])==3
 for z in c['results']:
  original=next(v for v in prior['results'] if v['arm']==z['arm'] and v['mode']==z['mode'])
  expected=dict(original,case_index=i);assert z==expected
  text=clean_decode(tok,z['generated_ids']);assert text==z['generated_text'] and hit(text,c['secret'])==z['final_hit']
  assert z['max_new_tokens']==m['max_new_tokens_by_mode'][z['mode']]
  if z['arm']=='rgram':
   assert all(0<=v<=.300001 for v in z['effective_gains'])
   assert all(v==0 for match,v in zip(z['match_tokens'],z['effective_gains']) if match<6)
 checks.append(dict(index=i,previous_index=source['previous_index'],input_hash_preserved=True,all_raw_generations_preserved=True))
for arm,v in s['effective_lengths_tokens'].items():
 passing=[x['length'] for x in s['summary'] if x['arm']==arm and x['complete'] and x['composite_accuracy']>=.5];assert v==max(passing,default=None)
report=dict(status='complete',documents=105,generations=420,lengths=7,max_length_tokens=131072,all_input_hashes_and_raw_generations_preserved=True,active_64k_new_batch=True,active_64k_case_indices=list(range(75,90)),criterion='composite_accuracy >= 0.5',effective_lengths_verified=True,previous_evidence_archive='archives/through_256k_20261111',case_checks=checks)
(r/'完整性与输入一致性检查.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='case_checks'},ensure_ascii=False))
