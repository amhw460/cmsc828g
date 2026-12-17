"""
GPU benchmarking and CUPTI per-kernel profiling helpers.

Used by both run_fusion_search.py (during dataset collection) and eval_top3_gpu.py
(during live 5-fold GPU evaluation). Times whole-graph latency using CUDA Graph
replay when possible to strip out Python/CPU launch jitter, and runs CUPTI
profiling to separate Triton kernel runtime from cuBLAS/cuDNN extern ops.
"""

import statistics
import time


def benchmark(call, inputs, warmup=3, repeats=5, iterations=20, use_cudagraph=True):
    """
    Time a compiled callable on GPU using CUDA events and return median/mean/IQR
    latency plus peak memory stats.

    Captures `iterations` back-to-back calls into a single CUDAGraph when possible
    so host launch overhead doesn't swamp small fusion differences. Falls back to
    a normal loop if the graph contains non-capturable ops.
    """
    import torch
    for _ in range(warmup):
        call(*inputs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()

    graph, cg_err = None, None
    if use_cudagraph and hasattr(torch.cuda, 'CUDAGraph'):
        try:
            # Warm up once on a side stream before capture (PyTorch CUDAGraph requirement)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                call(*inputs)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(iterations):
                    call(*inputs)
            torch.cuda.synchronize()
            graph = g
        except Exception as exc:
            graph, cg_err = None, f'{type(exc).__name__}: {str(exc)[:160]}'

    gpu_ms, wall_ms = [], []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record()
        if graph is not None:
            graph.replay()
        else:
            for _ in range(iterations):
                call(*inputs)
        end.record()
        end.synchronize()
        wall_ms.append((time.perf_counter() - t0) * 1000 / iterations)
        gpu_ms.append(start.elapsed_time(end) / iterations)

    del graph
    if any(not (0 < x < float('inf')) for x in gpu_ms):
        raise RuntimeError('Invalid GPU event timing')

    median = statistics.median(gpu_ms)
    stdev = statistics.stdev(gpu_ms) if len(gpu_ms) > 1 else 0
    s_gpu = sorted(gpu_ms)
    used_cg = bool(use_cudagraph and cg_err is None)
    return {
        'latency_ms': median, 'gpu_event_ms_per_call': gpu_ms,
        'gpu_event_min_ms': min(gpu_ms), 'gpu_event_max_ms': max(gpu_ms),
        'gpu_event_mean_ms': statistics.mean(gpu_ms), 'gpu_event_stdev_ms': stdev,
        'gpu_event_iqr_ms': s_gpu[3 * (len(s_gpu) - 1) // 4] - s_gpu[(len(s_gpu) - 1) // 4],
        'relative_stdev': stdev / median if len(gpu_ms) > 1 else 0,
        'noisy_timing': (stdev / median > 0.1) if len(gpu_ms) > 1 else False,
        'wall_ms_per_call': wall_ms, 'wall_median_ms': statistics.median(wall_ms),
        'allocated_before_bytes': allocated_before,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_increment_bytes': max(0, torch.cuda.max_memory_allocated() - allocated_before),
        'warmup_calls': warmup, 'repeats': repeats, 'calls_per_repeat': iterations,
        'cuda_graph_replay': used_cg, 'cuda_graph_fallback_reason': cg_err,
    }


def profile_kernels(call, inputs, iterations=10):
    """
    Profile `iterations` runs with PyTorch's CUPTI profiler and split GPU time
    into Triton kernels (key contains 'triton_') vs. extern kernels (cuBLAS/cuDNN).
    Returns per-kernel average times (used to supervise individual kernels during
    GNN training) along with total Triton and extern ms per call.
    """
    import torch
    from torch.profiler import profile, ProfilerActivity
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA], record_shapes=False, profile_memory=False, with_stack=False) as prof:
        for _ in range(iterations):
            call(*inputs)
        torch.cuda.synchronize()

    triton_kernels, triton_us, extern_us, triton_launches, extern_launches = [], 0.0, 0.0, 0, 0
    for evt in prof.key_averages():
        key = str(getattr(evt, 'key', ''))
        count = int(getattr(evt, 'count', 0) or 0)
        cuda_us = float(getattr(evt, 'self_device_time_total', 0.0) or getattr(evt, 'self_cuda_time_total', 0.0) or 0.0)
        if count <= 0 or cuda_us <= 0.0:
            continue
        per_call = cuda_us / iterations
        if 'triton_' in key:
            triton_us += per_call
            triton_launches += count
            triton_kernels.append({'name': key, 'count': count, 'launches_per_call': count / iterations, 'avg_us': cuda_us / count, 'total_us_per_call': per_call})
        else:
            extern_us += per_call
            extern_launches += count

    triton_kernels.sort(key=lambda x: x['name'])
    total_us = triton_us + extern_us
    return {
        'triton_kernel_timings': triton_kernels, 'triton_kernel_count_profiled': len(triton_kernels),
        'triton_launch_count': triton_launches / iterations, 'extern_launch_count': extern_launches / iterations,
        'triton_total_ms': triton_us / 1000.0, 'extern_total_ms': extern_us / 1000.0,
        'triton_fraction': triton_us / total_us if total_us > 0 else 0.0,
        'profile_iterations': iterations, 'per_kernel_triton_timings_performed': True,
    }


def _resolve_autotuner_class():
    """Locate Inductor's CachingAutotuner class across PyTorch 2.x module paths."""
    for mod_name in ('torch._inductor.runtime.triton_heuristics', 'torch._inductor.triton_heuristics', 'torch._inductor.triton_ops.autotune'):
        try:
            cls = getattr(__import__(mod_name, fromlist=['CachingAutotuner']), 'CachingAutotuner', None)
            if cls is not None:
                return cls
        except ImportError:
            continue
    return None


def selected_launch_configs(module, autotuner_class=None):
    """Inspect a compiled Inductor module and record the Triton launch configs (block sizes, warps, stages) it picked."""
    if module is None:
        return []
    autotuner_class = autotuner_class or _resolve_autotuner_class()
    if autotuner_class is None:
        return []
    result = []
    for name, value in sorted(vars(module).items()):
        if not isinstance(value, autotuner_class):
            continue
        launchers = getattr(value, 'launchers', None) or []
        choices = [l.config for l in launchers] if launchers else (getattr(value, 'configs', None) or [])
        cfgs = [{'kwargs': {k: v if isinstance(v, (str, int, float, bool, type(None))) else str(v) for k, v in c.kwargs.items()}, 'num_warps': c.num_warps, 'num_stages': c.num_stages} for c in choices]
        result.append({'wrapper_name': name, 'kernel_name': getattr(getattr(value, 'fn', None), '__name__', name), 'selected': len(launchers) == 1, 'configs': cfgs})
    return result
