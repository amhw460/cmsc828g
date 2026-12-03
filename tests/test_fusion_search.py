"""Offline tests for search, partition identity, journaling, split and export integrity."""
import contextlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fusion_policy import FusionCapture, DuplicatePartition, apply_merge, digest, legal_candidates, partition
from run_fusion_search import records, atomic_json, export_csv, select_rows, seed_for, save_program_state


class Node:
    def __init__(self, names, scheduler=None):
        self.names = set(names)
        self.scheduler = scheduler
        self.min_order = min(int(n[1:]) for n in names)
        self.read_writes = types.SimpleNamespace(reads=set(), writes=set())
        self.node = None
    def get_names(self): return self.names
    def get_name(self): return sorted(self.names)[0]
    def get_nodes(self): return [Node([n], self.scheduler) for n in sorted(self.names)]
    def get_device(self): return 'cuda:0'
    def debug_str(self): return ','.join(sorted(self.names))


class Fused:
    @classmethod
    def fuse(cls, left, right):
        return Node(left.names | right.names, left.scheduler)


class Scheduler:
    def __init__(self, n=4):
        self.nodes = [Node([f'n{i}'], self) for i in range(n)]
        self.name_to_fused_node = {n.get_name(): n for n in self.nodes}
        self.pruned = 0
    def get_possible_fusions(self):
        return [(a,b) for i,a in enumerate(self.nodes) for b in self.nodes[i+1:]]
    def can_fuse(self, a,b): return a is not b
    def will_fusion_create_cycle(self,a,b): return False
    def topological_sort_schedule(self): self.nodes.sort(key=lambda n:n.min_order)
    def prune_redundant_deps(self): self.pruned += 1
    def baseline(self):
        while len(self.nodes)>1:
            apply_merge(self, legal_candidates(self)[0], Fused)


class Tests(unittest.TestCase):
    def test_random_produces_partial_and_full_partitions(self):
        signatures = set()
        sizes = set()
        for seed in range(60):
            sched = Scheduler()
            cap = FusionCapture('random', seed, 'program', [])
            cap.choose(sched, Scheduler.baseline, Fused)
            signatures.add(cap.record['configuration_id'])
            sizes.add(len(sched.nodes))
            covered = [n for group in partition(sched.nodes) for n in group]
            self.assertEqual(sorted(covered), ['n0','n1','n2','n3'])
            for node in sched.nodes:
                for name in node.names:
                    self.assertIs(sched.name_to_fused_node[name],node)
        self.assertEqual(sizes, {1,2,3,4})
        self.assertGreater(len(signatures), 4)

    def test_seed_replay_and_program_identity(self):
        caps=[]
        for key in ['p','p','q']:
            sched=Scheduler()
            cap=FusionCapture('random',22,key,[])
            cap.choose(sched,Scheduler.baseline,Fused)
            caps.append(cap.record)
        self.assertEqual(caps[0],caps[1])
        self.assertNotEqual(caps[0]['configuration_id'],caps[2]['configuration_id'])
        self.assertEqual(seed_for(42,'p',3),seed_for(42,'p',3))
        self.assertNotEqual(seed_for(42,'p',3),seed_for(42,'p',4))

    def test_duplicate_aborts_before_artifact_callback(self):
        cap=FusionCapture('baseline',0,'p',[])
        cap.choose(Scheduler(),Scheduler.baseline,Fused)
        called=[]
        duplicate=FusionCapture('baseline',0,'p',[cap.record['configuration_id']],called.append)
        with self.assertRaises(DuplicatePartition):
            duplicate.choose(Scheduler(),Scheduler.baseline,Fused)
        self.assertTrue(duplicate.duplicate)
        self.assertEqual(called,[])

    def test_cycle_filter(self):
        sched=Scheduler()
        sched.will_fusion_create_cycle=lambda a,b: True
        self.assertEqual(legal_candidates(sched),[])
        with self.assertRaises(RuntimeError):
            apply_merge(sched,(sched.nodes[0],sched.nodes[1]),Fused)

    def test_partial_journal_repair_and_middle_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'trials.jsonl'
            p.write_bytes(b'{"a":1}\n{"b":')
            self.assertEqual(records(p,repair=True),[{'a':1}])
            self.assertEqual(p.read_text(),'{"a":1}\n')
            self.assertTrue(p.with_suffix('.partial').exists())
            p.write_text('{"a":1}\ninvalid\n{"b":2}\n')
            with self.assertRaises(json.JSONDecodeError): records(p,repair=True)

    def test_csv_only_passed_rows_and_speedup(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            atomic_json(out/'config.json',{'schema':'test'})
            p=out/'programs/p'
            p.mkdir(parents=True)
            rows=[{'program_id':'p','configuration_id':'a','policy':'baseline','status':'passed','latency_ms':2.,'ir_file':'a.gz'},
                  {'program_id':'p','configuration_id':'b','policy':'random','status':'passed','latency_ms':1.},
                  {'program_id':'p','configuration_id':'c','policy':'random','status':'compile_error','latency_ms':None}]
            (p/'trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            export_csv(out)
            import csv
            with (out/'samples.csv').open() as stream:
                values=list(csv.DictReader(stream))
            self.assertEqual(len(values),2)
            self.assertEqual(values[1]['speedup_vs_baseline'],'2.0')
            self.assertEqual(values[0]['ir_file'],'programs/p/a.gz')
            state={}
            save_program_state(p,state,rows)
            self.assertEqual(state['unique_configs'],3)
            self.assertEqual(state['valid_configs'],2)

    def test_real_corpus_split_integrity(self):
        project=Path(__file__).resolve().parents[1]
        if not (project/'data/paritybench-passed/manifest.jsonl').exists():
            project=Path('/Users/anish/Documents/pytorch-cost-model')
        if not project.exists(): self.skipTest('Corpus is unavailable')
        rows, assignments=select_rows(project/'data/paritybench-passed',project/'data/paritybench-splits')
        self.assertEqual(len(rows),7474)
        self.assertEqual(len(assignments),7474)
        self.assertEqual(set(assignments.values()),{'train','validation','test'})

    def test_benchmark_units_and_repetition(self):
        from unittest.mock import patch
        from benchmark_fusions import benchmark
        class Event:
            def __init__(self, **kwargs): pass
            def record(self): pass
            def synchronize(self): pass
            def elapsed_time(self, other): return 10.0
        cuda=types.SimpleNamespace(Event=Event, synchronize=lambda:None,
              reset_peak_memory_stats=lambda:None, memory_allocated=lambda:128,
              max_memory_allocated=lambda:256)
        calls=[]
        with patch.dict(sys.modules, {'torch':types.SimpleNamespace(cuda=cuda)}):
            timing=benchmark(lambda *x:calls.append(1), [], warmup=3,repeats=5,iterations=20)
        self.assertEqual(len(calls),103)
        self.assertEqual(timing['latency_ms'],0.5)
        self.assertEqual(timing['gpu_event_ms_per_call'],[0.5]*5)
        self.assertEqual(timing['peak_increment_bytes'],128)
        self.assertFalse(timing['isolated_kernel_timings_performed'])

    def test_selected_tile_settings(self):
        from benchmark_fusions import selected_launch_configs
        class Tuner: pass
        tuner=Tuner()
        cfg=types.SimpleNamespace(kwargs={'XBLOCK':128},num_warps=4,num_stages=2)
        tuner.launchers=[types.SimpleNamespace(config=cfg)]
        tuner.fn=types.SimpleNamespace(__name__='pointwise')
        tuner.configs=None
        value=selected_launch_configs(types.SimpleNamespace(triton_kernel=tuner),Tuner)
        self.assertTrue(value[0]['selected'])
        self.assertEqual(value[0]['configs'][0]['kwargs'],{'XBLOCK':128})
        self.assertEqual(value[0]['configs'][0]['num_warps'],4)

    def test_worker_timeout_is_enforced(self):
        from run_fusion_search import launch
        with tempfile.TemporaryDirectory() as d:
            code,reason=launch([sys.executable,'-c','import time; time.sleep(10)'],Path(d)/'log',.05)
            self.assertNotEqual(code,0)
            self.assertEqual(reason,'worker_timeout')

    def test_torch_capture_cpu_if_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest('No torch in this Python interpreter')
        # Tests capture/check semantics on the locally available torch version;
        # this is not a CUDA/2.0.1 adapter integration test.
        from fusion_workload import capture_workload
        class Model(torch.nn.Module):
            def forward(self,x): return {'out':x.sin()+x*x}
        model=Model().eval()
        with torch.no_grad():
            gm,inputs,reference=capture_workload(model,[torch.randn(8)],{},1e-3,1e-4)
        self.assertTrue(gm.graph is not None)
        self.assertEqual(len(inputs),1)


if __name__=='__main__': unittest.main()
