"""Static document batches: independent RWKV/SAM state and per-lane stopping.

Only scheduling changes. Inputs, greedy decoding, answer budgets and scoring are
identical to the single-document reference. Stopped lanes never append tokens or
update their address engines; their unused NPU slots run dummy tokens until the
remaining lanes finish. No padding is fed into any live document's recurrence.
"""
from collections import defaultdict
import json
from pathlib import Path
import time

import torch
from rosa_runtime import RosaAddressBatch
from rwkv_rosa.native.gpu_state import IncrementalAddress
from rwkv_rosa.native.needle_eval import build_case, clean_decode
from rwkv_rosa.native.cpu_compare import write_json

STOPS = (0, 65531, 65532)


def plan_batches(specs, slot, workers, batch_size, completed=()):
    if batch_size < 1 or workers < 1 or not 0 <= slot < workers:
        raise ValueError('Invalid batch/worker configuration')
    completed = set(completed)
    groups = defaultdict(list)
    for index in range(slot, len(specs), workers):
        if index not in completed:
            groups[specs[index]['length']].append(index)
    return [indices[start:start + batch_size]
            for indices in groups.values() for start in range(0, len(indices), batch_size)]


def stack_states(states):
    return [{key: torch.cat([state[layer][key] for state in states], dim=0)
             for key in states[0][layer]} for layer in range(len(states[0]))]


def prefill_documents(runner, cases, chunk, batched, progress):
    length=len(cases[0]['stem_ids'])
    if any(len(case['stem_ids'])!=length for case in cases):
        raise ValueError('Batched document lengths must match; no padding allowed')
    if batched:
        tokens=torch.tensor([case['stem_ids'] for case in cases],device='npu',dtype=torch.long)
        state=None
        for at in range(0,length,chunk):
            _,state=runner.features(tokens[:,at:at+chunk],state)
            progress(0,min(at+chunk,length))
        return state
    states=[]
    for lane,case in enumerate(cases):
        state=None
        for at in range(0,length,chunk):
            _,state=runner.features(case['stem_ids'][at:at+chunk],state)
            progress(lane,min(at+chunk,length))
        states.append(state)
    return stack_states(states)


def lane_state(state, lane):
    return [{key: value[lane:lane + 1] for key, value in layer.items()} for layer in state]


def batch_addresses(branches, finished):
    fields = ('addr_ids', 'raw_match_lens', 'fired_match_lens', 'valid_mask', 'special_mask')
    values = {key: torch.cat([getattr(branch.last, key) for branch in branches], dim=0)
              for key in fields}
    values['valid_mask'] = values['valid_mask'] & ~torch.tensor(finished, dtype=torch.bool)[:, None]
    return RosaAddressBatch(**values, source='independent_incremental_sam_batch')


@torch.inference_mode()
def audit_batch_graph(runner, state):
    batch = state[0]['att_x'].shape[0]
    tokens = torch.full((batch, 1), 33, device='npu', dtype=torch.long)
    eager, _ = runner.features(tokens, state)
    serial = torch.cat([runner.features([33], lane_state(state, lane))[0] for lane in range(batch)])
    runner.restore_decode_state(state)
    graphed = runner.decode_step([33] * batch)
    graph_error = float((eager.float() - graphed.float()).abs().max())
    serial_error = float((serial.float() - eager.float()).abs().max())
    torch.testing.assert_close(graphed, eager, rtol=0, atol=0)
    runner.restore_decode_state(state)
    return dict(batch_size=batch, graph_eager_hidden_max_abs_error=graph_error,
                serial_batched_hidden_max_abs_error=serial_error)


@torch.inference_mode()
def generate_batch(runner, hidden, prompt_state, branches, arm, budget, on_finish, progress):
    """Greedy decode one independent batch, notifying each lane exactly once."""
    batch = hidden.shape[0]
    runner.restore_decode_state(prompt_state)
    current = hidden
    ids = [[] for _ in range(batch)]
    finished = [False] * batch
    active = [0] * batch
    matches = [[] for _ in range(batch)]
    gains = [[] for _ in range(batch)]
    began = time.monotonic()
    for step in range(budget):
        if arm == 'rgram':
            runner.adapter.addresses = batch_addresses(branches, finished)
            after = runner.adapter.inject_post_norm(current)
            stats = runner.adapter.batch_stats
            for lane in range(batch):
                if not finished[lane]:
                    active[lane] += stats['residual_rms'][lane] > 0
                    matches[lane].append(int(branches[lane].last.fired_match_lens[0, 0]))
                    gains[lane].append(stats['dynamic_scale_max'][lane])
            logits = runner.body.head(after)
        else:
            logits = runner.body.head(current)
        tokens = logits.argmax(-1).reshape(batch).tolist()
        feed = [0] * batch
        for lane, token in enumerate(tokens):
            if finished[lane]:
                continue
            ids[lane].append(token)
            if token in STOPS or step + 1 == budget:
                finished[lane] = True
                on_finish(lane, ids[lane], active[lane], matches[lane], gains[lane], time.monotonic() - began)
            else:
                feed[lane] = token
                if arm == 'rgram':
                    branches[lane].update_one(token)
        if all(finished):
            break
        current = runner.decode_step(feed)
        if (step + 1) % 32 == 0:
            progress(step + 1)
    runner.sync()


@torch.inference_mode()
def evaluate_batches(args, runner, tokenizer, manifest, status):
    from evaluate_npu import score
    out = Path(args.output)
    specs = manifest['cases']
    arms = args.arms.split(',')
    use_rgram = 'rgram' in arms
    if use_rgram:
        runner.adapter.track_batch_stats = True
    completed = set()
    for index in range(args.slot, len(specs), args.workers):
        path = out / 'cases' / f'{index:04d}.json'
        if not path.exists():
            continue
        if not args.resume:
            raise RuntimeError('Existing case requires explicit --resume: ' + str(path))
        prior = json.loads(path.read_text())
        if prior.get('status') == 'complete':
            assert prior['index'] == index and prior['spec'] == specs[index]
            assert len(prior['results']) == 2 * len(arms)
            assert {(x['arm'], x['mode']) for x in prior['results']} == {
                (arm, mode) for arm in arms for mode in ('qa', 'exact_prefix')}
            completed.add(index)
    batches = plan_batches(specs, args.slot, args.workers, args.batch_size, completed)
    profile = []
    graph_audits = []
    audited_sizes = set()
    for members in batches:
        began = time.monotonic()
        cases = [build_case(tokenizer, **{k: specs[i][k] for k in ('length', 'depth', 'seed', 'difficulty')},
                            prompt_template='rwkv') for i in members]
        assert all(len(case['answer_ids']) == 3 for case in cases)
        length = cases[0]['length']
        assert all(len(case['stem_ids']) == length for case in cases)
        batch = len(members)
        status('document_prefill', index=members[0], indices=members, length=length,
               processed_tokens=0, batch_size=batch)
        started = time.monotonic()
        # Default B=1 prefill preserves baseline BF16 operation shapes. The
        # explicit experimental flag permits B>1 prefill and records its mode.
        def prefill_progress(lane,processed):
            status('document_prefill',index=members[lane],indices=members,length=length,
                   processed_tokens=processed,batch_size=batch,batch_prefill=args.batch_prefill)
        state=prefill_documents(runner,cases,args.chunk,args.batch_prefill,prefill_progress)
        runner.sync()
        prefill = time.monotonic() - started
        memories = []
        if use_rgram:
            for case in cases:
                memory = IncrementalAddress()
                memory.prefill(case['stem_ids'])
                memories.append(memory)
        records = []
        paths = [out / 'cases' / f'{index:04d}.json' for index in members]
        for index, case in zip(members, cases):
            record = {key: value for key, value in case.items() if key not in ('stem_ids', 'suffix_ids')}
            record.update(status='running', index=index, spec=specs[index],
                          document_prefill_seconds=prefill, prefill_seconds_scope='shared_batch_wall',
                          results=[], physical_device=args.device, batch_size=batch, batch_members=members,
                          batch_prefill=args.batch_prefill)
            records.append(record)
        for mode in ('qa', 'exact_prefix'):
            hiddens, states, suffix_memories = [], [], []
            # Queries can have unequal token lengths. Evaluate exact suffixes per
            # lane and then concatenate states, avoiding recurrence-altering pads.
            for lane, case in enumerate(cases):
                suffix = case['suffix_ids'][mode]
                h, prompt_state = runner.features(suffix, lane_state(state, lane))
                hiddens.append(h[:, -1:].clone())
                states.append(prompt_state)
                if use_rgram:
                    memory = memories[lane].clone()
                    for token in suffix:
                        memory.update_one(token)
                    suffix_memories.append(memory)
            hidden = torch.cat(hiddens, dim=0)
            prompt_state = stack_states(states)
            del hiddens, states
            if batch not in audited_sizes:
                graph_audits.append(audit_batch_graph(runner, prompt_state))
                audited_sizes.add(batch)
                write_json(out / f'batch_graph_audit_{args.slot}.json', dict(audits=graph_audits))
            for arm in arms:
                status('generation', index=members[0], indices=members, length=length, mode=mode,
                       arm=arm, generated_tokens=0, batch_size=batch)
                branches = [memory.clone() for memory in suffix_memories] if arm == 'rgram' else None
                budget = manifest['max_new_tokens_by_mode'][mode]

                def finish(lane, ids, active, matches, gains, elapsed):
                    case, index = cases[lane], members[lane]
                    text = clean_decode(tokenizer, ids)
                    row = dict(arm=arm, mode=mode, length=length, case_index=index,
                               generated_ids=ids, generated_text=text, **score(text, case['secret']),
                               generated_tokens=len(ids), max_new_tokens=budget,
                               hit_generation_limit=len(ids) == budget and ids[-1] not in STOPS,
                               decode_seconds=elapsed, decode_seconds_scope='batch_wall_until_lane_finished',
                               rosa_nonzero_steps=active, match_tokens=matches, effective_gains=gains,
                               batch_size=batch)
                    records[lane]['results'].append(row)
                    write_json(paths[lane], records[lane])
                    print(json.dumps(dict(index=index, length=length, depth=case['depth'], arm=arm,
                                          mode=mode, hit=row['final_hit'], tokens=len(ids),
                                          prefill_seconds=prefill, decode_seconds=elapsed, batch_size=batch)), flush=True)

                def progress(step):
                    status('generation', index=members[0], indices=members, length=length, mode=mode,
                           arm=arm, generated_tokens=step, batch_size=batch)

                generate_batch(runner, hidden, prompt_state, branches, arm, budget, finish, progress)
        for path, record in zip(paths, records):
            record['status'] = 'complete'
            write_json(path, record)
        profile.append(dict(members=members, length=length, batch_size=batch,
                            wall_seconds=time.monotonic() - began, prefill_wall_seconds=prefill,
                            batch_prefill=args.batch_prefill))
        write_json(out / f'batch_profile_{args.slot}.json', dict(batches=profile,
                   peak_npu_allocated_bytes=torch.npu.max_memory_allocated(),
                   peak_npu_reserved_bytes=torch.npu.max_memory_reserved()))
        del state, prompt_state, memories, suffix_memories, branches, hidden, cases
    status('complete', cases_assigned=len(range(args.slot, len(specs), args.workers)))
