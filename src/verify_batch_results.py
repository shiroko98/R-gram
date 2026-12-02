"""Re-score live batch experiments and compare every document with the baseline."""
import argparse
import json
from pathlib import Path
import time

import test_driver as driver


def load_live(home, arm):
    directory = driver.completed_output(home)
    payload = json.loads((directory/'result.json').read_text())
    assert payload['mode'] == 'live_single_model', 'Only actual model inference can validate batching'
    source = Path(payload['source_directory'])
    assert source == directory
    manifest = json.loads((source/'manifest.json').read_text())
    rows, effective, evidence = driver.analyze(source, arm, manifest)
    assert rows == payload['rows'] and effective == payload['effective_length_tokens']
    assert evidence == payload['evidence']
    assert len(manifest['cases']) == 105 and len(evidence) == 210
    assert [row['length_tokens'] for row in rows] == [2048,4096,8192,16384,32768,65536,131072]
    assert driver.fingerprint(driver.protocol(manifest)) == payload['protocol_sha256']
    cases = [json.loads((source/'cases'/f'{index:04d}.json').read_text()) for index in range(105)]
    return directory, payload, cases


def compare_cases(left, right, arm):
    differences, hit_differences = [], []
    for old, new in zip(left, right):
        for key in ('index','spec','stem_sha256','secret','answer_ids','needle_start'):
            assert old[key] == new[key], (key, old['index'])
        a = {row['mode']: row for row in old['results'] if row['arm'] == arm}
        b = {row['mode']: row for row in new['results'] if row['arm'] == arm}
        assert set(a) == set(b) == {'qa','exact_prefix'}
        for mode in a:
            x, y = a[mode], b[mode]
            assert x['max_new_tokens'] == y['max_new_tokens']
            item = dict(index=old['index'], length_tokens=old['length'], mode=mode,
                        baseline_hit=x['final_hit'], batch_hit=y['final_hit'])
            if x['final_hit'] != y['final_hit']:
                hit_differences.append(item)
            if x['generated_ids'] != y['generated_ids']:
                at = next((i for i,(u,v) in enumerate(zip(x['generated_ids'],y['generated_ids'])) if u!=v),
                          min(len(x['generated_ids']),len(y['generated_ids'])))
                differences.append(dict(item, first_token_difference=at,
                                        baseline_tokens=x['generated_tokens'], batch_tokens=y['generated_tokens']))
    return differences, hit_differences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--baseline-root', type=Path)
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=[4])
    parser.add_argument('--require-exact-tokens', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    baseline_root = (args.baseline_root or root/'b1').resolve()
    historical_root = driver.ROOT/'runs/progress_128k_20261111'
    results = []
    for arm in ('base','rgram'):
        old_dir, old, old_cases = load_live(baseline_root/arm, arm)
        historical = [json.loads((historical_root/arm/'cases'/f'{i:04d}.json').read_text()) for i in range(105)]
        compatibility, old_hit_diffs = compare_cases(historical, old_cases, arm)
        assert not compatibility and not old_hit_diffs, 'batch=1 changed reference output'
        for batch in args.batch_sizes:
            directory, payload, cases = load_live(root/f'b{batch}'/arm, arm)
            assert payload['protocol_sha256'] == old['protocol_sha256']
            token_differences, hit_differences = compare_cases(old_cases, cases, arm)
            baseline_execution = json.loads((old_dir/'execution.json').read_text())
            execution = json.loads((directory/'execution.json').read_text())
            assert execution['batch_size'] == batch and baseline_execution['batch_size'] == 1
            assert not execution['resume'] and not baseline_execution['resume']
            passing = (payload['rows'] == old['rows'] and
                       payload['effective_length_tokens'] == old['effective_length_tokens'] and not hit_differences)
            if args.require_exact_tokens:
                passing = passing and not token_differences
            result = dict(arm=arm,batch_size=batch,passed=passing,
                          documents=105,generations=210,baseline_directory=str(old_dir),directory=str(directory),
                          rows_equal=payload['rows']==old['rows'],per_case_hits_equal=not hit_differences,
                          exact_tokens_equal=not token_differences,token_difference_count=len(token_differences),
                          token_differences=token_differences,hit_differences=hit_differences,
                          baseline_wall_seconds=baseline_execution['inference_wall_seconds'],
                          batch_wall_seconds=execution['inference_wall_seconds'],
                          speedup=baseline_execution['inference_wall_seconds']/execution['inference_wall_seconds'],
                          effective_length_tokens=payload['effective_length_tokens'],rows=payload['rows'])
            results.append(result)
    report=dict(passed=all(row['passed'] for row in results),checked_at=time.time(),
                baseline_batch1_matches_historical_tokens=True,results=results)
    target=root/'batch_accuracy_and_speed.json';driver.write_json(target,report)
    for row in results:
        print(json.dumps({key:value for key,value in row.items() if key not in ('rows','token_differences')},ensure_ascii=False))
    if not report['passed']:
        raise SystemExit('Batch precision alignment failed; see '+str(target))


if __name__=='__main__':main()
