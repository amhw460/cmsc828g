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
    # Stateful inference and random outputs need a separate benchmark/reset protocol.
    before = cpu_snapshot((args, kwargs, model_state))
    reference = cpu_snapshot(model(*args, **kwargs))
    assert_close((args, kwargs, model_state), before, 0, 0)
    second = model(*args, **kwargs)
    assert_close(second, reference, rtol, atol)
    assert_close((args, kwargs, model_state), before, 0, 0)
    del second, before
    captured = {}

    def backend(gm, example_inputs):
        if 'gm' in captured:
            raise RuntimeError('Multiple captured graphs are not supported for one dataset instance')
        captured['gm'] = gm

        def execute(*flat_inputs):
            captured['inputs'] = list(flat_inputs)  # actual tensors, not backend fake examples
            return gm(*flat_inputs)
        return execute

    compiled = torch.compile(model, backend=backend, fullgraph=True)
    output = compiled(*args, **kwargs)
    assert_close(output, reference, rtol, atol)
    if 'gm' not in captured or 'inputs' not in captured:
        raise RuntimeError('No compiler computation was captured')
    gm, flat_inputs = captured['gm'], captured['inputs']
    graph_reference = cpu_snapshot(gm(*flat_inputs))
    del output, reference, compiled
    return gm, flat_inputs, graph_reference
