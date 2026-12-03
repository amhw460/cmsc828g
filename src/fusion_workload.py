"""Load unchanged source and original input recipes; capture real Dynamo backend inputs."""
import hashlib
import importlib.util
import random
import sys
from pathlib import Path


def move(value, device):
    import torch
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    if isinstance(value, tuple):
        values = [move(v, device) for v in value]
        return type(value)(*values) if hasattr(value, '_fields') else tuple(values)
    if isinstance(value, list):
        return [move(v, device) for v in value]
    return value


def scale_batch(value, scale):
    """Scale dim-0 batch size by slicing/repeating to preserve dtype and value distributions."""
    import torch
    if scale == 1.0:
        return value
    if isinstance(value, torch.Tensor):
        if value.ndim >= 2 and value.shape[0] >= 2:
            b = value.shape[0]
            target = max(1, int(round(b * scale)))
            if target == b:
                return value
            if target < b:
                return value[:target].contiguous()
            reps = (target + b - 1) // b
            return value.repeat((reps,) + (1,) * (value.ndim - 1))[:target].contiguous()
        return value
    if isinstance(value, tuple):
        vals = [scale_batch(v, scale) for v in value]
        return type(value)(*vals) if hasattr(value, '_fields') else tuple(vals)
    if isinstance(value, list):
        return [scale_batch(v, scale) for v in value]
    if isinstance(value, dict):
        return {k: scale_batch(v, scale) for k, v in value.items()}
    return value


def load_workload(row, corpus, seed):
    import numpy as np
    import torch
    from _input_helpers import _mock_config, _mock_layer
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    source = (Path(corpus) / row['program_file']).resolve()
    if not source.is_relative_to(Path(corpus).resolve()):
        raise ValueError('Source path escapes corpus')
    if hashlib.sha256(source.read_bytes()).hexdigest() != row['file_sha256']:
        raise ValueError('Source checksum mismatch')
    spec = importlib.util.spec_from_file_location('fusion_' + row['id'], source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if row.get('loader') == 'kernelbench':
        raw_init = module.get_init_inputs() if hasattr(module, 'get_init_inputs') else []
        if isinstance(raw_init, tuple) and len(raw_init) == 2 and isinstance(raw_init[0], (list, tuple)) and isinstance(raw_init[1], dict):
            init_args, init_kwargs = raw_init
        elif isinstance(raw_init, dict):
            init_args, init_kwargs = [], raw_init
        else:
            init_args, init_kwargs = list(raw_init), {}
        model = module.Model(*init_args, **init_kwargs).eval().to('cuda')
        raw_inputs = module.get_inputs()
        if isinstance(raw_inputs, tuple) and len(raw_inputs) == 2 and isinstance(raw_inputs[0], (list, tuple)) and isinstance(raw_inputs[1], dict):
            args, kwargs = raw_inputs
        elif isinstance(raw_inputs, (list, tuple)):
            args, kwargs = list(raw_inputs), {}
        else:
            args, kwargs = [raw_inputs], {}
        scale = float(row.get('batch_scale', 1.0))
        args = scale_batch(args, scale)
        kwargs = scale_batch(kwargs, scale)
        return model, move(args, 'cuda'), move(kwargs, 'cuda')
    namespace = dict(vars(module))
    for key, value in {'torch': torch, 'np': np, '_mock_config': _mock_config,
                       '_mock_layer': _mock_layer, 'MSELoss': torch.nn.MSELoss}.items():
        namespace.setdefault(key, value)
    args, kwargs = eval(row['input_spec_expressions'][0], namespace)()
    model = module.PROGRAM(*args, **kwargs).eval().to('cuda')
    args, kwargs = eval(row['input_spec_expressions'][1], namespace)()
    return model, move(args, 'cuda'), move(kwargs, 'cuda')


def describe(value, aliases=None, include_storage=True):
    import torch
    aliases = {} if aliases is None else aliases
    if isinstance(value, torch.Tensor):
        storage = (str(value.device), value.untyped_storage().data_ptr()) if include_storage else None
        if include_storage:
            aliases.setdefault(storage, len(aliases))
        return {'type': 'tensor', 'shape': [x if isinstance(x, int) else str(x) for x in value.shape], 'stride': [x if isinstance(x, int) else str(x) for x in value.stride()],
                'dtype': str(value.dtype), 'device': str(value.device),
                'storage_offset': value.storage_offset(), 'storage_alias': aliases.get(storage),
                'requires_grad': value.requires_grad}
    if isinstance(value, (tuple, list)):
        return {'type': type(value).__name__, 'items': [describe(v, aliases, include_storage) for v in value]}
    if isinstance(value, dict):
        return {'type': 'dict', 'items': [[str(k), describe(v, aliases, include_storage)] for k, v in value.items()]}
    return {'type': type(value).__name__, 'value': repr(value)}


def cpu_snapshot(value):
    import torch
    from torch.utils._pytree import tree_map
    return tree_map(lambda x: x.detach().cpu().clone() if isinstance(x, torch.Tensor) else x, value)


def clone_tensors(value):
    import torch
    from torch.utils._pytree import tree_map
    return tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, value)


def assert_close(actual, expected, rtol, atol):
    import torch
    torch.testing.assert_close(cpu_snapshot(actual), expected, rtol=rtol, atol=atol,
                               equal_nan=True, check_device=False)


def capture_workload(model, args, kwargs, rtol, atol):
    import torch
    import torch._dynamo
    torch._dynamo.config.suppress_errors = False
    torch._dynamo.reset()
    model_state = dict(model.named_parameters()) | dict(model.named_buffers())
    # Allow internal inplace ops (e.g. ReLU(inplace=True) on intermediate activations),
    # while rejecting workloads that mutate caller-visible inputs or model state,
    # or produce nondeterministic outputs across repeated calls.
    before_inputs = cpu_snapshot((args, kwargs))
    before_state = cpu_snapshot(model_state)
    args1, kwargs1 = clone_tensors((args, kwargs))
    reference = cpu_snapshot(model(*args1, **kwargs1))
    assert_close((args1, kwargs1), before_inputs, 0, 0)
    assert_close(model_state, before_state, 0, 0)
    args2, kwargs2 = clone_tensors((args, kwargs))
    second = model(*args2, **kwargs2)
    assert_close(second, reference, rtol, atol)
    assert_close((args2, kwargs2), before_inputs, 0, 0)
    assert_close(model_state, before_state, 0, 0)
    del args1, kwargs1, args2, kwargs2, second, before_inputs, before_state
    captured = {}

    def backend(gm, example_inputs):
        if 'gm' in captured:
            raise RuntimeError('Multiple captured graphs are not supported for one dataset instance')
        captured['gm'] = gm

        def execute(*flat_inputs):
            # Clone before executing gm so stored flat_inputs are guaranteed pristine.
            captured['inputs'] = clone_tensors(list(flat_inputs))
            return gm(*flat_inputs)
        return execute

    compiled = torch.compile(model, backend=backend, fullgraph=True)
    cap_args, cap_kwargs = clone_tensors((args, kwargs))
    output = compiled(*cap_args, **cap_kwargs)
    assert_close(output, reference, rtol, atol)
    if 'gm' not in captured or 'inputs' not in captured:
        raise RuntimeError('No compiler computation was captured')
    gm, flat_inputs = captured['gm'], captured['inputs']
    before_flat = cpu_snapshot(flat_inputs)
    test_flat = clone_tensors(flat_inputs)
    graph_reference = cpu_snapshot(gm(*test_flat))
    assert_close(test_flat, before_flat, 0, 0)
    del output, reference, compiled, cap_args, cap_kwargs, before_flat, test_flat
    return gm, flat_inputs, graph_reference
