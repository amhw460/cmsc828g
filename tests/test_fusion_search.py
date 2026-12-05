"""Offline tests for search, partition identity, journaling, graph features, and cost-model training."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fusion_policy import FusionCapture, DuplicatePartition, apply_merge, digest, legal_candidates, partition
from run_fusion_search import records, atomic_json, export_csv, select_rows, seed_for, save_program_state
from build_kernel_graphs import (
    OP_VOCAB,
    build_buffer_dtype_map,
    build_kernel_graph,
    canonical_kernel_signature,
    extract_op_presence,
    parse_iteration_space,
    parse_node_features,
)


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
    def get_possible_fusions(self, nodes=None):
        ns = self.nodes if nodes is None else nodes
        return [(a,b) for i,a in enumerate(ns) for b in ns[i+1:]]
    def can_fuse(self, a,b): return a is not b
    def will_fusion_create_cycle(self,a,b): return False
    def topological_sort_schedule(self, nodes=None):
        ns = self.nodes if nodes is None else nodes
        ns = sorted(ns, key=lambda n:n.min_order)
        self.nodes = ns
        return ns
    def prune_redundant_deps(self, nodes=None): self.pruned += 1
    def baseline(self, nodes=None):
        ns = list(self.nodes if nodes is None else nodes)
        while len(ns)>1:
            ns = apply_merge(self, ns, legal_candidates(self, ns)[0], Fused)
        self.nodes = ns
        return ns


class Tests(unittest.TestCase):
    def test_random_produces_partial_and_full_partitions(self):
        signatures = set()
        sizes = set()
        for seed in range(60):
            sched = Scheduler()
            cap = FusionCapture('random', seed, 'program', [])
            out_nodes = cap.choose(sched, sched.nodes, Scheduler.baseline, Fused)
            signatures.add(cap.record['configuration_id'])
            sizes.add(len(out_nodes))
            covered = [n for group in partition(out_nodes) for n in group]
            self.assertEqual(sorted(covered), ['n0','n1','n2','n3'])
            for node in out_nodes:
                for name in node.names:
                    self.assertIs(sched.name_to_fused_node[name],node)
        self.assertEqual(sizes, {1,2,3,4})
        self.assertGreater(len(signatures), 4)

    def test_seed_replay_and_program_identity(self):
        caps=[]
        for key in ['p','p','q']:
            sched=Scheduler()
            cap=FusionCapture('random',22,key,[])
            cap.choose(sched,sched.nodes,Scheduler.baseline,Fused)
            caps.append(cap.record)
        self.assertEqual(caps[0],caps[1])
        self.assertNotEqual(caps[0]['configuration_id'],caps[2]['configuration_id'])
        self.assertEqual(seed_for(42,'p',3),seed_for(42,'p',3))
        self.assertNotEqual(seed_for(42,'p',3),seed_for(42,'p',4))

    def test_duplicate_aborts_before_artifact_callback(self):
        sched=Scheduler()
        cap=FusionCapture('baseline',0,'p',[])
        cap.choose(sched,sched.nodes,Scheduler.baseline,Fused)
        called=[]
        sched2=Scheduler()
        duplicate=FusionCapture('baseline',0,'p',[cap.record['configuration_id']],called.append)
        with self.assertRaises(DuplicatePartition):
            duplicate.choose(sched2,sched2.nodes,Scheduler.baseline,Fused)
        self.assertTrue(duplicate.duplicate)
        self.assertEqual(called,[])

    def test_cycle_filter(self):
        sched=Scheduler()
        sched.will_fusion_create_cycle=lambda a,b: True
        self.assertEqual(legal_candidates(sched, sched.nodes),[])
        with self.assertRaises(RuntimeError):
            apply_merge(sched,sched.nodes,(sched.nodes[0],sched.nodes[1]),Fused)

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
            with (out/'samples.csv').open() as stream:
                values=list(csv.DictReader(stream))
            self.assertEqual(len(values),2)
            self.assertEqual(values[1]['speedup_vs_baseline'],'2.0')
            self.assertEqual(values[0]['ir_file'],'programs/p/a.gz')
            state={}
            save_program_state(p,state,rows)
            self.assertEqual(state['unique_configs'],3)
            self.assertEqual(state['valid_configs'],2)

    def test_unified_corpus_split_integrity(self):
        project=Path(__file__).resolve().parents[1]
        if not (project/'data/unified-corpus/manifest.jsonl').exists():
            self.skipTest('Unified corpus is unavailable')
        rows, assignments=select_rows(project/'data/unified-corpus',project/'data/unified-splits')
        self.assertGreater(len(rows), 0)
        self.assertEqual(len(assignments), len(rows))
        self.assertEqual(set(assignments.values()), {'train','validation','test'})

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

    def test_op_presence_no_substring_false_positives(self):
        # "padding", "scatter", "softmax", "argmax", "cumsum" must NOT trigger add/cat/max/sum
        vec = extract_op_presence("def body(self, ops):\n    x = ops.load('buf0', i)\n", ["padding_1", "scatter_2", "cumsum_0"])
        hits = {OP_VOCAB[i] for i, v in enumerate(vec) if v > 0.5}
        self.assertEqual(hits, set())

        vec2 = extract_op_presence("def body(self, ops):\n    a = ops.add(x, y)\n    b = ops.erf(a)\n", ["mul_3"])
        hits2 = {OP_VOCAB[i] for i, v in enumerate(vec2) if v > 0.5}
        self.assertEqual(hits2, {"add", "erf", "mul"})

    def test_reduction_write_bytes_and_broadcast_read_bytes(self):
        # Mirrors real TorchInductor reduction node where writes contain both (1024, 532512) and (1024,)
        node = {
            "members": ["buf1"],
            "kind": "SchedulerNode",
            "components": [{"name": "buf1", "dtype": "torch.float32", "size": ["128", "8", "1", "1"], "stride": ["8", "1", "1024", "1024"], "origins": ["add_1"]}],
            "reads": [
                {"buffer": "arg1_1", "index": "c1", "kind": "MemoryDep", "size": ["128", "64", "66564"]},
                {"buffer": "buf0", "index": "c0", "kind": "MemoryDep", "size": ["1024"]},
            ],
            "writes": [
                {"buffer": "buf1", "index": "c0", "kind": "MemoryDep", "size": ["1024", "532512"]},
                {"buffer": "buf1", "index": "c0", "kind": "MemoryDep", "size": ["1024"]},
            ],
            "loop_ir": "buf1.group.iteration = (1024, 532512)\nreduction = ops.reduction('buf1', torch.float32, torch.float32, 'sum', idx, x)",
        }
        buf_map = build_buffer_dtype_map([node, {"members": ["buf0"], "components": [{"dtype": "torch.float16"}], "writes": [{"buffer": "buf0"}]}])
        feat, meta = parse_node_features(node, buf_elem_bytes=buf_map)
        self.assertEqual(parse_iteration_space(node["loop_ir"], 1), (1024, 532512))
        self.assertEqual(meta["is_reduction"], 1)
        # Write bytes must be 1024 * 4 = 4096, NOT (1024*532512 + 1024) * 4!
        self.assertEqual(meta["write_bytes"], 1024 * 4)
        # Read bytes: arg1_1 indexed by c1 -> 64 * 4 = 256, buf0 is float16 -> 1024 * 2 = 2048
        self.assertEqual(meta["read_bytes"], 64 * 4 + 1024 * 2)
        self.assertEqual(len(feat), 4 + 6 + 14 + 6 + len(OP_VOCAB))

        g, summary = build_kernel_graph(["buf1"], {"buf1": node}, buf_elem_bytes=buf_map)
        sig1 = canonical_kernel_signature(g)
        sig2 = canonical_kernel_signature(g)
        self.assertEqual(sig1, sig2)
        self.assertEqual(summary["write_bytes"], 4096)

    def test_selective_router_eliminates_regressions(self):
        try:
            import numpy as np
            from train_cost_model import evaluate_selective_router
        except ImportError:
            self.skipTest('numpy/torch unavailable')
        cfgs = [
            {"program_id": "p1", "policy": "baseline", "triton_total_ms": 10.0, "latency_ms": 20.0},
            {"program_id": "p1", "policy": "random", "triton_total_ms": 8.0, "latency_ms": 18.0},   # real win
            {"program_id": "p2", "policy": "baseline", "triton_total_ms": 10.0, "latency_ms": 20.0},
            {"program_id": "p2", "policy": "random", "triton_total_ms": 12.0, "latency_ms": 22.0},  # regression
        ]
        # Seeds agree strongly on p1 (10 -> 7), disagree on p2 (10 -> 9.9, 10.5, 9.8)
        seed_preds = [
            np.array([10.0, 7.0, 10.0, 9.9]),
            np.array([10.0, 7.1, 10.0, 10.5]),
            np.array([10.0, 6.9, 10.0, 9.8]),
        ]
        res = evaluate_selective_router(cfgs, seed_preds, margin=0.05, min_agree=1.0)
        self.assertEqual(res["routed_to_model"], 1)
        self.assertEqual(res["routed_to_stock"], 1)
        self.assertEqual(res["regressions_any"], 0)
        self.assertGreater(res["triton_speedup_geo"], 1.1)

    def test_torch_capture_cpu_if_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest('No torch in this Python interpreter')
        from fusion_workload import capture_workload
        class Model(torch.nn.Module):
            def forward(self,x): return {'out':x.sin()+x*x}
        model=Model().eval()
        with torch.no_grad():
            gm,inputs,reference=capture_workload(model,[torch.randn(8)],{},1e-3,1e-4)
        self.assertTrue(gm.graph is not None)
        self.assertEqual(len(inputs),1)


if __name__=='__main__': unittest.main()
