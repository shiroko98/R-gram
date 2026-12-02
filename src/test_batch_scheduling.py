"""CPU-only regressions for batching isolation, stopping and explicit resumption."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from evaluate_npu_batch import plan_batches, stack_states, lane_state, generate_batch, batch_addresses, prefill_documents
from rwkv_rosa.native.gpu_state import IncrementalAddress
import test_driver as driver


class ScheduleTests(unittest.TestCase):
    def test_batch_prefill_tokens_chunk_state_and_no_padding(self):
        cases=[{'stem_ids':[1,2,3,4,5]},{'stem_ids':[6,7,8,9,10]}]
        class Runner:
            calls=[]
            def features(self,tokens,state):
                tokens=torch.as_tensor(tokens)
                if tokens.ndim==1:tokens=tokens[None]
                self.calls.append(tokens.tolist())
                total=tokens.sum(-1,keepdim=True)+(0 if state is None else state[0]['sum'])
                return None,[{'sum':total}]
        serial=Runner();expected=prefill_documents(serial,cases,2,False,lambda *x:None)
        batched=Runner();batched.calls=[];tensor=torch.tensor
        def cpu_tensor(*a,**kw):kw.pop('device',None);return tensor(*a,**kw)
        with patch('evaluate_npu_batch.torch.tensor',cpu_tensor):
            actual=prefill_documents(batched,cases,2,True,lambda *x:None)
        self.assertEqual(actual[0]['sum'].tolist(),expected[0]['sum'].tolist())
        self.assertEqual(batched.calls,[[[1,2],[6,7]],[[3,4],[8,9]],[[5],[10]]])
        with self.assertRaises(ValueError):prefill_documents(batched,[cases[0],{'stem_ids':[1]}],2,True,lambda *x:None)

    def test_batch_prefill_protocol_is_separate_and_default_compatible(self):
        manifest=json.loads((driver.ROOT/'manifest.json').read_text())
        serial=driver.protocol(manifest)
        self.assertNotIn('batch_prefill',serial)
        batched=driver.protocol(dict(manifest,batch_prefill=True))
        self.assertTrue(batched['batch_prefill'])
        self.assertNotEqual(driver.fingerprint(serial),driver.fingerprint(batched))
        self.assertEqual(serial,driver.protocol(dict(manifest,batch_prefill=False)))

    def test_lengths_tail_resume_and_multicard_partition(self):
        specs = [{'length': length} for length in (2048, 4096) for _ in range(15)]
        groups = plan_batches(specs, 0, 1, 4)
        self.assertEqual([len(x) for x in groups], [4, 4, 4, 3] * 2)
        self.assertEqual([i for group in groups for i in group], list(range(30)))
        for group in groups:
            self.assertEqual(len({specs[i]['length'] for i in group}), 1)
        assigned = [i for slot in range(4) for group in plan_batches(specs, slot, 4, 4, (0, 5, 17)) for i in group]
        self.assertEqual(sorted(assigned), [i for i in range(30) if i not in (0, 5, 17)])
        self.assertEqual(len(assigned), len(set(assigned)))

    def test_state_lanes_do_not_alias(self):
        states = [[{'wkv': torch.full((1, 2, 2), float(i)), 'att_x': torch.full((1, 3), float(i))}] for i in range(4)]
        batched = stack_states(states)
        batched[0]['wkv'][1].add_(100)
        self.assertEqual(states[1][0]['wkv'][0, 0, 0], 1)
        self.assertEqual(lane_state(batched, 0)[0]['wkv'][0, 0, 0], 0)
        self.assertEqual(lane_state(batched, 1)[0]['wkv'][0, 0, 0], 101)

    def test_per_lane_stop_and_generation_limit(self):
        sequences = [[0], [8, 9, 65531], [4, 5, 6, 7]]
        class Runner:
            step = 0
            feeds = []
            def __init__(self):self.body = SimpleNamespace(head=self.head)
            def head(self, hidden):
                result = torch.full((3, 1, 65536), -100.)
                for lane, ids in enumerate(sequences):result[lane, 0, ids[min(self.step, len(ids)-1)]] = 100.
                return result
            def restore_decode_state(self, state):pass
            def decode_step(self, tokens):self.feeds.append(tokens);self.step += 1;return torch.zeros(3, 1, 2)
            def sync(self):pass
        runner = Runner();finished = {}
        generate_batch(runner, torch.zeros(3, 1, 2), None, None, 'base', 4,
                       lambda lane, ids, *details: finished.update({lane: ids}), lambda step: None)
        self.assertEqual(finished, dict(enumerate(sequences)))
        self.assertEqual(runner.feeds[0][0], 0)
        self.assertEqual(runner.feeds[-1][1], 0)

    def test_address_mask_and_independent_histories(self):
        branches = [SimpleNamespace(last=IncrementalAddress.pack([candidate], [length]))
                    for candidate, length in ((100, 7), (200, 9))]
        result = batch_addresses(branches, [True, False])
        self.assertEqual(result.addr_ids.tolist(), [[100], [200]])
        self.assertEqual(result.valid_mask.tolist(), [[False], [True]])
        self.assertEqual(branches[0].last.valid_mask.tolist(), [[True]])

    def test_compiled_sam_clones_are_independent(self):
        original = IncrementalAddress();original.prefill([101, 102, 103, 101, 102])
        branch = original.clone();expected = IncrementalAddress()
        expected.prefill([101, 102, 103, 101, 102])
        saved = original.last.addr_ids.clone()
        branch.update_one(103)
        self.assertTrue(torch.equal(saved, original.last.addr_ids))
        original.update_one(104);expected.update_one(104)
        for field in ('addr_ids', 'fired_match_lens', 'valid_mask'):
            self.assertTrue(torch.equal(getattr(original.last, field), getattr(expected.last, field)))

    def test_default_fresh_and_explicit_resume_forward_batch_argument(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / 'base';home.mkdir();(home / 'cases').mkdir()
            old = home / 'cases/0000.json';old.write_text(json.dumps({'results': [{'arm': 'base'}, {'arm': 'base'}]}))
            old_hash = driver.sha(old);(home/'manifest.json').write_text('{}')
            commands, outputs, initial = [], [], []
            class Worker:
                stdout = [];returncode = 0
                def __init__(self, cmd, **kw):
                    commands.append(cmd);out = Path(cmd[cmd.index('--output')+1])
                    initial.append(driver.progress_state(out, 'base', 105, [6])[0])
                def poll(self):return 0
            def report(out, source, arm, manifest, kind, run_id, log):
                outputs.append(out);return {'arm': arm}
            args = SimpleNamespace(arm='base', devices=None, device=6, archive=False,
                                   output=str(home), output_root=None, resume=False, compare_with=None, batch_size=4)
            with patch.object(driver.subprocess, 'Popen', Worker), patch.object(driver, 'report', report), \
                    patch.object(driver, 'compare'), redirect_stdout(io.StringIO()):
                driver.run(args);driver.run(args)
                self.assertNotEqual(outputs[0], outputs[1]);self.assertEqual(initial, [0, 0])
                (outputs[-1]/'cases').mkdir();(outputs[-1]/'cases/0000.json').write_bytes(old.read_bytes())
                args.resume = True;driver.run(args)
            self.assertEqual(outputs[-1], outputs[-2]);self.assertEqual(initial[-1], 2)
            self.assertNotIn('--resume', commands[0]);self.assertIn('--resume', commands[-1])
            self.assertEqual(commands[-1][commands[-1].index('--batch-size')+1], '4')
            self.assertEqual(driver.sha(old), old_hash)


if __name__ == '__main__':unittest.main()
