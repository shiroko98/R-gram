"""Rescore current raw generations and render the active 2K–128K comparison."""
import argparse,csv,html,json,re
from pathlib import Path
from collections import defaultdict
from third_party.rwkv_lm_v7.tokenizer import TRIE_TOKENIZER

def clean_decode(tokenizer,ids):
 visible=[]
 for token in ids:
  if token in (0,65531,65532):break
  visible.append(token)
 return b''.join(tokenizer.idx2token.get(i,f'<unk:{i}>'.encode()) for i in visible).decode('utf-8',errors='replace')

def hit(text,secret):
 if '<think>' in text and '</think>' not in text:return False
 final=text.rsplit('</think>',1)[-1];first=re.search(r'(?<!\d)\d{6}(?!\d)',final)
 return bool(first and first.group()==secret)

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output)
 m=json.loads((out/'manifest.json').read_text());specs=m['cases'];arms=m.get('arms',['base','rgram']);data=defaultdict(list)
 tok=TRIE_TOKENIZER(str(Path(__file__).parent/'rwkv_vocab_v20230424.txt'));records=[];completed=0
 assert all(s['length']<=131072 for s in specs),'Current evaluation ends at128K; historical data uses its preserved report.'
 for index,spec in enumerate(specs):
  path=out/'cases'/f'{index:04d}.json'
  if not path.exists():continue
  c=json.loads(path.read_text());assert c['index']==index and c['spec']==spec
  if c['status']=='complete':completed+=1
  seen=set()
  for z in c['results']:
   key=z['arm'],z['mode'];assert key not in seen and z['arm'] in arms;seen.add(key)
   text=clean_decode(tok,z['generated_ids']);assert text==z['generated_text'] and hit(text,c['secret'])==z['final_hit']
   assert z['case_index']==index and z['max_new_tokens']==m['max_new_tokens_by_mode'][z['mode']]
   assert z['generated_tokens']==len(z['generated_ids'])<=z['max_new_tokens']
   data[spec['length'],*key].append(z['final_hit']);records.append(z)
 rows=[];lengths=sorted({s['length'] for s in specs})
 for length in lengths:
  n=sum(s['length']==length for s in specs)
  for arm in arms:
   q=data[length,arm,'qa'];pre=data[length,arm,'exact_prefix'];full=len(q)==len(pre)==n
   rows.append(dict(length=length,arm=arm,expected_cases_per_task=n,qa_cases=len(q),qa_correct=sum(q),prefix_cases=len(pre),prefix_correct=sum(pre),qa_accuracy=sum(q)/len(q) if q else None,prefix_accuracy=sum(pre)/len(pre) if pre else None,composite_accuracy=(sum(q)+sum(pre))/(2*n) if full else None,complete=full))
 effective={arm:max((x['length'] for x in rows if x['arm']==arm and x['complete'] and x['composite_accuracy']>=.5),default=None) for arm in arms}
 summary=dict(status='complete' if completed==len(specs) and len(records)==len(specs)*2*len(arms) else 'partial',completed_cases=completed,expected_cases=len(specs),generated_answers=len(records),expected_answers=len(specs)*2*len(arms),summary=rows,maximum_length_composite_ge_50=effective,effective_lengths_tokens=effective,independent_raw_generation_rescore=True,length_threshold=.5,length_threshold_inclusive=True,effective_length_definition='max tested L with (QA_accuracy + prefix_accuracy)/2 >= 0.5',tested_lengths_tokens=lengths,active_maximum_length_tokens=131072,primary_batch_replacement=m.get('primary_batch_replacement'),active_protocol_revision=m.get('active_protocol_revision'))
 (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
 lines=['# R-gram综合任务准确率结果表','',f'完成文档：{completed}/{len(specs)}。测试长度为2K至128K。','',
 '每档15个文档，5个位置、3次重复。Base与R-gram使用相同输入与种子；greedy生成，自然问答上限512 tokens，前缀补全上限128 tokens。64K采用新批15例。','',
 '| 上下文长度 | 自然问答 Base | 自然问答 R-gram | 前缀补全 Base | 前缀补全 R-gram | 综合准确率 Base | 综合准确率 R-gram |','|---|---|---|---|---|---|---|']
 for length in lengths:
  both={arm:next((x for x in rows if x['length']==length and x['arm']==arm),None) for arm in ('base','rgram')}
  def cell(arm,mode):
   z=both[arm]
   return f'{z[mode+"_correct"]}/15，{100*z[mode+"_accuracy"]:.2f}%' if z and z['complete'] else '待完成'
  def comp(arm):
   z=both[arm];return f'{100*z["composite_accuracy"]:.2f}%' if z and z['complete'] else '待完成'
  lines.append('| '+' | '.join([f'{length//1024}K',cell('base','qa'),cell('rgram','qa'),cell('base','prefix'),cell('rgram','prefix'),comp('base'),comp('rgram')])+' |')
 lines+=['','综合任务准确率＝自然问答准确率与前缀补全准确率的算术平均。','判定标准：综合任务准确率大于等于50%的档位通过。有效长度取通过档位中的最大已测文档长度。','']
 for arm in arms:lines.append(f'{"Base" if arm=="base" else "R-gram"}有效长度：'+(str(effective[arm]//1024)+'K。' if effective[arm] else '无。'))
 if effective.get('base') and effective.get('rgram'):lines+=['',f'最终结果：Base有效长度{effective["base"]//1024}K提升至R-gram有效长度{effective["rgram"]//1024}K，为原来的{effective["rgram"]/effective["base"]:g}倍。']
 lines+=['','证据：`manifest.json`、`cases/`、`summary.json`。历史实验另存归档，当前表仅列2K至128K。','']
 (out/'结果表.md').write_text('\n'.join(lines))
 with (out/'结果表.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 rendered=[];table=False
 for line in lines:
  if line.startswith('|'):
   if re.match(r'^\|[-| ]+\|$',line):continue
   if not table:rendered.append('<table>');table=True
   rendered.append('<tr>'+''.join('<td>'+html.escape(v.strip())+'</td>' for v in line.strip('|').split('|'))+'</tr>')
  else:
   if table:rendered.append('</table>');table=False
   if line:rendered.append('<h1>'+html.escape(line[2:])+'</h1>' if line.startswith('# ') else '<p>'+html.escape(line)+'</p>')
 if table:rendered.append('</table>')
 (out/'结果表.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>R-gram结果表</title><style>body{font:15px system-ui;max-width:1250px;margin:40px auto;padding:0 20px}table{border-collapse:collapse;width:100%}td{padding:12px;border-bottom:1px solid #ddd}tr:nth-child(even){background:#f3f7fc}</style>'+''.join(rendered)+'</html>')
 print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
