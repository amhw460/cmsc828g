"""
Workload loading, precision casting, batch scaling, and FX graph capture.

Each benchmark in data/unified-corpus/ is a standalone Python file defining
Model, get_inputs(), and optionally get_init_inputs(). This module loads a
program, checks its sha256 against manifest.jsonl, moves it to CUDA in the
requested dtype (fp32/bf16/fp16), scales batch size if needed, and captures a
single fullgraph FX GraphModule after verifying determinism and no side effects.
"""

import hashlib
import importlib.util
import random
import sys
from pathlib import Path


def move(value, device, float_dtype=None):
    """Recursively move tensors in nested args/kwargs to device (and cast floats if requested)."""
    import torch
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=float_dtype) if (float_dtype is not None and value.is_floating_point()) else value.to(device)
    if isinstance(value, dict):
        return {k: move(v, device, float_dtype=float_dtype) for k, v in value.items()}
    if isinstance(value, tuple):
        vals = [move(v, device, float_dtype=float_dtype) for v in value]
        return type(value)(*vals) if hasattr(value, '_fields') else tuple(vals)
    if isinstance(value, list):
        return [move(v, device, float_dtype=float_dtype) for v in value]
    return value


def resolve_precision(precision: str | None):
    """Map precision string ('fp32', 'bf16', 'fp16') to a torch.dtype (None keeps fp32)."""
    import torch
    if not precision or precision == 'fp32':
        return None
    if precision == 'bf16':
        return torch.bfloat16
    if precision == 'fp16':
        return torch.float16
    raise ValueError(f'Unsupported precision: {precision}')


def scale_batch(value, scale):
    """
    Scale dim 0 of >=2D tensors by slicing (scale < 1) or repeating (scale > 1).
    We slice/repeat instead of resampling random inputs so dtypes and value
    distributions stay identical across 0.5x / 1x / 2x / 4x batch-scale variants.
    """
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
    """
    Load one manifest entry from disk, verify its sha256, instantiate Model in
    eval mode on CUDA, and return (model, args, kwargs) with precision and batch
    scaling applied.
    """
    import numpy as np
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    source = (Path(corpus) / row['program_file']).resolve()
    if not source.is_relative_to(Path(corpus).resolve()):
        raise ValueError('Source path escapes corpus')
    if hashlib.sha256(source.read_bytes()).hexdigest() != row['file_sha256']:
        raise ValueError('Source checksum mismatch')

    spec = importlib.util.spec_from_file_location('fusion_' + row['id'], source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    float_dtype = resolve_precision(row.get('precision', 'fp32'))
    raw_init = module.get_init_inputs() if hasattr(module, 'get_init_inputs') else []
    if isinstance(raw_init, tuple) and len(raw_init) == 2 and isinstance(raw_init[0], (list, tuple)) and isinstance(raw_init[1], dict):
        init_args, init_kwargs = raw_init
    elif isinstance(raw_init, dict):
        init_args, init_kwargs = [], raw_init
    else:
        init_args, init_kwargs = list(raw_init), {}

    model = module.Model(*init_args, **init_kwargs).eval()
    model = model.to(device='cuda', dtype=float_dtype) if float_dtype is not None else model.to('cuda')

    raw_inputs = module.get_inputs()
    if isinstance(raw_inputs, tuple) and len(raw_inputs) == 2 and isinstance(raw_inputs[0], (list, tuple)) and isinstance(raw_inputs[1], dict):
        args, kwargs = raw_inputs
    elif isinstance(raw_inputs, (list, tuple)):
        args, kwargs = list(raw_inputs), {}
    else:
        args, kwargs = [raw_inputs], {}

    scale = float(row.get('batch_scale', 1.0))
    return model, move(scale_batch(args, scale), 'cuda', float_dtype=float_dtype), move(scale_batch(kwargs, scale), 'cuda', float_dtype=float_dtype)


def describe(value, aliases=None, include_storage=True):
    """Serialize tensor metadata (shape, stride, dtype, storage aliasing) into JSON for reproducibility hashing."""
    import torch
    aliases = {} if aliases is None else aliases
    if isinstance(value, torch.Tensor):
        storage = (str(value.device), value.untyped_storage().data_ptr()) if include_storage else None
        if include_storage:
            aliases.setdefault(storage, len(aliases))
        return {
            'type': 'tensor', 'shape': [x if isinstance(x, int) else str(x) for x in value.shape],
            'stride': [x if isinstance(x, int) else str(x) for x in value.stride()],
            'dtype': str(value.dtype), 'device': str(value.device),
            'storage_offset': value.storage_offset(), 'storage_alias': aliases.get(storage), 'requires_grad': value.requires_grad,
        }
    if isinstance(value, (tuple, list)):
        return {'type': type(value).__name__, 'items': [describe(v, aliases, include_storage) for v in value]}
    if isinstance(value, dict):
        return {'type': 'dict', 'items': [[str(k), describe(v, aliases, include_storage)] for k, v in value.items()]}
    return {'type': type(value).__name__, 'value': repr(value)}


def cpu_snapshot(value):
    """Clone all tensors in a nested structure onto CPU so reference outputs don't hog GPU VRAM."""
    import torch
    from torch.utils._pytree import tree_map
    return tree_map(lambda x: x.detach().cpu().clone() if isinstance(x, torch.Tensor) else x, value)


def clone_tensors(value):
    """Deep-clone tensors in place on their current device to isolate each run from input mutation."""
    import torch
    from torch.utils._pytree import tree_map
    return tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, value)


def assert_close(actual, expected, rtol, atol):
    """Check compiled output against the eager CPU reference snapshot."""
    import torch
    torch.testing.assert_close(cpu_snapshot(actual), expected, rtol=rtol, atol=atol, equal_nan=True, check_device=False)


def capture_workload(model, args, kwargs, rtol, atol):
    """
    Validate a model in eager mode and capture a single fullgraph FX GraphModule.

    Runs the model twice on cloned inputs to make sure it's deterministic and
    doesn't mutate inputs, parameters, or buffers (otherwise repeated timings
    would drift). Then captures the flattened FX graph via torch.compile(..., fullgraph=True)
    and returns (gm, flat_inputs, graph_reference).
    """
    import torch, torch._dynamo
    torch._dynamo.config.suppress_errors = False
    torch._dynamo.reset()

    # Two eager passes check both determinism and zero in-place mutation of inputs/state
    model_state = dict(model.named_parameters()) | dict(model.named_buffers())
    before_inputs, before_state = cpu_snapshot((args, kwargs)), cpu_snapshot(model_state)
    args1, kwargs1 = clone_tensors((args, kwargs))
    reference = cpu_snapshot(model(*args1, **kwargs1))
    assert_close((args1, kwargs1), before_inputs, 0, 0); assert_close(model_state, before_state, 0, 0)

    args2, kwargs2 = clone_tensors((args, kwargs))
    second = model(*args2, **kwargs2)
    assert_close(second, reference, rtol, atol)
    assert_close((args2, kwargs2), before_inputs, 0, 0); assert_close(model_state, before_state, 0, 0)
    del args1, kwargs1, args2, kwargs2, second, before_inputs, before_state

    captured = {}

    def backend(gm, example_inputs):
        # Refuse graph breaks — we need one clean FX graph per dataset instance
        if 'gm' in captured:
            raise RuntimeError('Multiple captured graphs are not supported for one dataset instance')
        captured['gm'] = gm
        def execute(*flat_inputs):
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
    before_flat, test_flat = cpu_snapshot(flat_inputs), clone_tensors(flat_inputs)
    graph_reference = cpu_snapshot(gm(*test_flat))
    assert_close(test_flat, before_flat, 0, 0)
    del output, reference, compiled, cap_args, cap_kwargs, before_flat, test_flat
    return gm, flat_inputs, graph_reference
