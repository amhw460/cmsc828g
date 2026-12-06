"""TorchInductor scheduler fusion search hooks for modern PyTorch (2.5–2.9+); no torch import at module load."""
from contextlib import contextmanager
import hashlib
import inspect
import json
import random


class DuplicatePartition(Exception):
    pass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def members(node):
    if hasattr(node, 'get_names'):
        return tuple(sorted(node.get_names()))
    if hasattr(node, 'get_nodes'):
        return tuple(sorted(n.get_name() for n in node.get_nodes()))
    return (node.get_name(),)


def partition(nodes):
    return sorted([list(members(n)) for n in nodes])


def _get_possible_fusions(scheduler, nodes):
    """Call scheduler.get_possible_fusions compatible with both modern (nodes arg) and mock schedulers."""
    sig = inspect.signature(scheduler.get_possible_fusions)
    if len(sig.parameters) >= 1:
        return scheduler.get_possible_fusions(nodes)
    return scheduler.get_possible_fusions()


def legal_candidates(scheduler, nodes=None, relaxed=False):
    if nodes is None:
        nodes = list(scheduler.nodes)
    if not relaxed:
        pairs = [
            (a, b)
            for a, b in _get_possible_fusions(scheduler, nodes)
            if scheduler.can_fuse(a, b) and not scheduler.will_fusion_create_cycle(a, b)
        ]
        return sorted(pairs, key=lambda p: (members(p[0]), members(p[1])))

    # Relaxed mode: union get_possible_fusions() with direct pairwise can_fuse checks
    # so random search can discover merges that Inductor's score heuristic normally skips.
    nodes_list = list(nodes)
    window = len(nodes_list) if len(nodes_list) <= 64 else 32
    seen_keys = set()
    pairs = []

    def consider(a, b):
        if a is b:
            return
        k = (members(a), members(b))
        if k in seen_keys:
            return
        if scheduler.can_fuse(a, b) and not scheduler.will_fusion_create_cycle(a, b):
            seen_keys.add(k)
            pairs.append((a, b))

    for a, b in _get_possible_fusions(scheduler, nodes_list):
        consider(a, b)
    for i, a in enumerate(nodes_list):
        for j in range(i + 1, min(len(nodes_list), i + 1 + window)):
            consider(a, nodes_list[j])
    return sorted(pairs, key=lambda p: (members(p[0]), members(p[1])))


def apply_merge(scheduler, nodes, pair, fused_class=None):
    """Apply a single legal fusion merge matching PyTorch 2.9 Scheduler.fuse_nodes_once bookkeeping."""
    left, right = pair
    if not scheduler.can_fuse(left, right) or scheduler.will_fusion_create_cycle(left, right):
        raise RuntimeError('Fusion candidate became invalid')
    if hasattr(scheduler, 'get_backend'):
        device = left.get_device()
        merged = scheduler.get_backend(device).fuse(left, right)
    elif fused_class is not None:
        merged = fused_class.fuse(left, right)
    else:
        raise RuntimeError('Cannot fuse nodes: scheduler has no get_backend and no fused_class provided')

    remaining = [n for n in nodes if n is not left and n is not right]
    remaining.append(merged)
    scheduler.name_to_fused_node.update({n.get_name(): merged for n in merged.get_nodes()})

    ordered = sorted(remaining, key=lambda n: n.min_order)
    topo_sig = inspect.signature(scheduler.topological_sort_schedule)
    if len(topo_sig.parameters) >= 1:
        ordered = scheduler.topological_sort_schedule(ordered)
    else:
        scheduler.nodes = ordered
        scheduler.topological_sort_schedule()
        ordered = list(scheduler.nodes)

    prune_sig = inspect.signature(scheduler.prune_redundant_deps)
    if len(prune_sig.parameters) >= 1:
        scheduler.prune_redundant_deps(ordered)
    else:
        scheduler.prune_redundant_deps()
    return ordered


def dep_record(dep):
    try:
        idx = str(dep.index)
    except (AttributeError, NotImplementedError):
        idx = ''
    try:
        sz = [str(x) for x in dep.size]
    except (AttributeError, NotImplementedError):
        sz = []
    return {
        'kind': type(dep).__name__,
        'buffer': str(dep.name),
        'index': idx,
        'size': sz,
    }


def node_record(node):
    rw = getattr(node, 'read_writes', None)
    reads = sorted([dep_record(d) for d in getattr(rw, 'reads', ())], key=str) if rw is not None else []
    writes = sorted([dep_record(d) for d in getattr(rw, 'writes', ())], key=str) if rw is not None else []
    result = {
        'members': list(members(node)),
        'kind': type(node).__name__,
        'device': str(node.get_device()),
        'reads': reads,
        'writes': writes,
    }
    components = []
    for child in node.get_nodes():
        item = {'name': child.get_name(), 'kind': type(child).__name__}
        raw = getattr(child, 'node', None)
        item['origins'] = sorted(str(getattr(n, 'name', n)) for n in getattr(raw, 'origins', ()) or ())
        for name in ('get_size', 'get_stride', 'get_dtype'):
            try:
                value = getattr(raw, name)()
                item[name[4:]] = [str(x) for x in value] if isinstance(value, (tuple, list)) else str(value)
            except (AttributeError, TypeError, NotImplementedError):
                pass
        components.append(item)
    result['components'] = components
    result['loop_ir'] = node.debug_str()
    return result


def schedule_node_names(node_schedule):
    """Extract ordered scheduler node names from a TritonScheduling.define_kernel node_schedule."""
    names = []
    for item in node_schedule or ():
        if hasattr(item, 'get_names'):
            names.extend(sorted(str(x) for x in item.get_names()))
        elif hasattr(item, 'get_nodes'):
            names.extend(sorted(str(n.get_name()) for n in item.get_nodes()))
        elif hasattr(item, 'get_name'):
            names.append(str(item.get_name()))
    return names


class FusionCapture:
    def __init__(self, kind, seed, program_key, seen, on_partition=None, relax_heuristics=False):
        self.kind = kind
        self.seed = seed
        self.program_key = program_key
        self.seen = set(seen)
        self.on_partition = on_partition
        self.relax_heuristics = bool(relax_heuristics)
        self.scheduler_calls = 0
        self.record = None
        self.duplicate = False
        self.code = None
        self.module = None
        self.defined_kernels = []

    def choose(self, scheduler, nodes, original_fuse, fused_class=None):
        self.scheduler_calls += 1
        if self.scheduler_calls != 1:
            raise RuntimeError('Expected one forward scheduler graph; refusing ambiguous labels')
        current_nodes = list(nodes) if nodes is not None else list(scheduler.nodes)
        initial = partition(current_nodes)
        # Serialize every pre-fusion child node BEFORE merging so internal reads/writes and
        # per-child loop_ir are preserved (FusedSchedulerNode.debug_str only lists member names).
        pre_fusion_nodes = [node_record(n) for n in current_nodes]
        stock_choices = len(legal_candidates(scheduler, current_nodes, relaxed=False))
        relaxed_choices = (
            len(legal_candidates(scheduler, current_nodes, relaxed=True))
            if self.relax_heuristics
            else stock_choices
        )
        use_relaxed = self.relax_heuristics and self.kind != 'baseline'
        initial_choices = relaxed_choices if use_relaxed else stock_choices
        trace = []
        if self.kind == 'baseline':
            orig_sig = inspect.signature(original_fuse)
            if len(orig_sig.parameters) >= 2:
                current_nodes = original_fuse(scheduler, current_nodes)
            else:
                original_fuse(scheduler)
                current_nodes = list(scheduler.nodes)
            merge_budget = None
        else:
            rng = random.Random(self.seed)
            merge_budget = 0 if self.kind == 'scheduler_unfused' else rng.randrange(max(1, len(current_nodes)))
            for _ in range(merge_budget):
                candidates = legal_candidates(scheduler, current_nodes, relaxed=use_relaxed)
                if not candidates:
                    break
                pair = rng.choice(candidates)
                trace.append([list(members(pair[0])), list(members(pair[1]))])
                current_nodes = apply_merge(scheduler, current_nodes, pair, fused_class=fused_class)

        groups = partition(current_nodes)
        key = digest({'program_key': self.program_key, 'partition': groups})
        self.record = {
            'configuration_id': key,
            'partition': groups,
            'pre_fusion_partition': initial,
            'pre_fusion_nodes': pre_fusion_nodes,
            'initial_candidate_count': initial_choices,
            'stock_initial_candidate_count': stock_choices,
            'relaxed_initial_candidate_count': relaxed_choices,
            'scheduler_group_count': len(groups),
            'merge_budget': merge_budget,
            'merge_history': trace,
            'policy': self.kind,
            'search_seed': self.seed,
            'relaxed_heuristics': self.relax_heuristics,
        }
        if key in self.seen:
            self.duplicate = True
            raise DuplicatePartition(key)
        self.record['scheduler_nodes'] = [node_record(n) for n in current_nodes]
        if self.on_partition:
            self.on_partition(self.record)
        return current_nodes

    @contextmanager
    def installed(self):
        from pathlib import Path
        from torch._inductor import scheduler as sched
        from torch._inductor.graph import GraphLowering
        from torch._inductor.codegen import triton as triton_codegen

        original_fuse = sched.Scheduler.fuse_nodes
        original_compile = GraphLowering.compile_to_module
        triton_cls = getattr(triton_codegen, 'TritonScheduling', None)
        original_define_kernel = getattr(triton_cls, 'define_kernel', None) if triton_cls is not None else None
        capture = self

        def fuse(instance, nodes=None):
            return capture.choose(instance, nodes, original_fuse, sched.FusedSchedulerNode)

        def compile_module(instance):
            module = original_compile(instance)
            capture.module = module
            mod_file = getattr(module, '__file__', None) or getattr(module, 'path', None)
            if mod_file and Path(mod_file).exists():
                capture.code = Path(mod_file).read_text()
            return module

        def define_kernel(instance, src_code, node_schedule, *args, **kwargs):
            kernel_name = original_define_kernel(instance, src_code, node_schedule, *args, **kwargs)
            capture.defined_kernels.append({
                'call_ordinal': len(capture.defined_kernels),
                'wrapper_name': str(kernel_name),
                'source_sha256': hashlib.sha256(str(src_code).encode('utf-8')).hexdigest(),
                'node_names': schedule_node_names(node_schedule),
            })
            return kernel_name

        sched.Scheduler.fuse_nodes = fuse
        GraphLowering.compile_to_module = compile_module
        if triton_cls is not None and original_define_kernel is not None:
            triton_cls.define_kernel = define_kernel
        try:
            yield self
        finally:
            sched.Scheduler.fuse_nodes = original_fuse
            GraphLowering.compile_to_module = original_compile
            if triton_cls is not None and original_define_kernel is not None:
                triton_cls.define_kernel = original_define_kernel
