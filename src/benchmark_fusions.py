"""Repeated batch timings (with CUDA Graph replay + automatic fallback) + CUPTI per-kernel Triton profiling."""
import statistics
import time


def benchmark(call, inputs, warmup=3, repeats=5, iterations=20, use_cudagraph=True):
    import torch
    for _ in range(warmup):
        output = call(*inputs)
        del output
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()

    # Capture a CUDA graph around the inner timing loop when supported so whole-graph latency
    # measures pure GPU execution without CPU kernel-launch jitter. Fall back cleanly on capture error.
    graph = None
    cg_fallback_reason = None
    if use_cudagraph and hasattr(torch.cuda, 'CUDAGraph'):
        try:
            # Side stream warmup before capture (required by CUDA Graph capture rules)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                out = call(*inputs)
                del out
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(iterations):
                    out = call(*inputs)
                    del out
            torch.cuda.synchronize()
            graph = g
        except Exception as exc:
            graph = None
            cg_fallback_reason = f'{type(exc).__name__}: {str(exc)[:160]}'

    gpu_ms, wall_ms = [], []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record()
        if graph is not None:
            graph.replay()
        else:
            for _ in range(iterations):
                output = call(*inputs)
                del output
        end.record()
        end.synchronize()
        wall_ms.append((time.perf_counter() - t0) * 1000 / iterations)
        gpu_ms.append(start.elapsed_time(end) / iterations)

    del graph
    if any(not (0 < x < float('inf')) for x in gpu_ms):
        raise RuntimeError('Invalid GPU event timing')
    median = statistics.median(gpu_ms)
    return {
        'latency_ms': median,
        'gpu_event_ms_per_call': gpu_ms,
        'gpu_event_min_ms': min(gpu_ms),
        'gpu_event_max_ms': max(gpu_ms),
        'gpu_event_mean_ms': statistics.mean(gpu_ms),
        'gpu_event_stdev_ms': statistics.stdev(gpu_ms) if len(gpu_ms) > 1 else 0,
        'gpu_event_iqr_ms': sorted(gpu_ms)[3 * (len(gpu_ms) - 1) // 4] - sorted(gpu_ms)[(len(gpu_ms) - 1) // 4],
        'relative_stdev': (statistics.stdev(gpu_ms) / median) if len(gpu_ms) > 1 else 0,
        'noisy_timing': ((statistics.stdev(gpu_ms) / median) > 0.1) if len(gpu_ms) > 1 else False,
        'wall_ms_per_call': wall_ms,
        'wall_median_ms': statistics.median(wall_ms),
        'allocated_before_bytes': allocated_before,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_increment_bytes': max(0, torch.cuda.max_memory_allocated() - allocated_before),
        'warmup_calls': warmup,
        'repeats': repeats,
        'calls_per_repeat': iterations,
        'timing_scope': 'whole_compiled_FX_graph',
        'timing_method': 'CUDA events around CUDA Graph replay' if cg_fallback_reason is None and use_cudagraph else 'CUDA events around repeated calls; each observation is a batch mean',
        'cuda_graph_replay': bool(use_cudagraph and cg_fallback_reason is None),
        'cuda_graph_fallback_reason': cg_fallback_reason,
        'includes': 'all kernels in GPU timeline' if (use_cudagraph and cg_fallback_reason is None) else 'all kernels and gaps in GPU timeline, including host dispatch gaps',
        'excludes': 'Dynamo capture, compilation, warmup, host-to-device input preparation',
        'isolated_kernel_timings_performed': False,
    }


def profile_kernels(call, inputs, iterations=10):
    """Profile per-kernel GPU durations via torch.profiler (CUPTI), separating Triton vs extern."""
    import torch
    from torch.profiler import profile, ProfilerActivity
    torch.cuda.synchronize()
    with profile(
        activities=[ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        for _ in range(iterations):
            output = call(*inputs)
            del output
        torch.cuda.synchronize()

    triton_kernels = []
    triton_us_per_call = 0.0
    extern_us_per_call = 0.0
    triton_launches_total = 0
    extern_launches_total = 0
    for evt in prof.key_averages():
        key = str(getattr(evt, 'key', ''))
        count = int(getattr(evt, 'count', 0) or 0)
        # PyTorch 2.4+ uses self_device_time_total (us); older versions use self_cuda_time_total.
        cuda_us = float(
            getattr(evt, 'self_device_time_total', 0.0)
            or getattr(evt, 'self_cuda_time_total', 0.0)
            or 0.0
        )
        if count <= 0 or cuda_us <= 0.0:
            continue
        per_call_us = cuda_us / iterations
        if 'triton_' in key:
            triton_us_per_call += per_call_us
            triton_launches_total += count
            triton_kernels.append({
                'name': key,
                'count': count,
                'launches_per_call': count / iterations,
                'avg_us': cuda_us / count,
                'total_us_per_call': per_call_us,
            })
        else:
            extern_us_per_call += per_call_us
            extern_launches_total += count

    triton_kernels.sort(key=lambda x: x['name'])
    total_us = triton_us_per_call + extern_us_per_call
    return {
        'triton_kernel_timings': triton_kernels,
        'triton_kernel_count_profiled': len(triton_kernels),
        'triton_launch_count': triton_launches_total / iterations,
        'extern_launch_count': extern_launches_total / iterations,
        'triton_total_ms': triton_us_per_call / 1000.0,
        'extern_total_ms': extern_us_per_call / 1000.0,
        'triton_fraction': (triton_us_per_call / total_us) if total_us > 0 else 0.0,
        'profile_iterations': iterations,
        'per_kernel_triton_timings_performed': True,
    }


def _resolve_autotuner_class():
    for mod_name in (
        'torch._inductor.runtime.triton_heuristics',
        'torch._inductor.triton_heuristics',
        'torch._inductor.triton_ops.autotune',
    ):
        try:
            mod = __import__(mod_name, fromlist=['CachingAutotuner'])
            cls = getattr(mod, 'CachingAutotuner', None)
            if cls is not None:
                return cls
        except ImportError:
            continue
    return None


def selected_launch_configs(module, autotuner_class=None):
    """Read actual Triton launch choices after warmup/timing without additional tuning."""
    if module is None:
        return []
    if autotuner_class is None:
        autotuner_class = _resolve_autotuner_class()
    if autotuner_class is None:
        return []
    result = []
    for name, value in sorted(vars(module).items()):
        if not isinstance(value, autotuner_class):
            continue
        launchers = getattr(value, 'launchers', None) or []
        choices = [launcher.config for launcher in launchers] if launchers else (getattr(value, 'configs', None) or [])
        result.append({
            'wrapper_name': name,
            'kernel_name': getattr(getattr(value, 'fn', None), '__name__', name),
            'selected': len(launchers) == 1,
            'configs': [
                {
                    'kwargs': {
                        k: v if isinstance(v, (str, int, float, bool, type(None))) else str(v)
                        for k, v in cfg.kwargs.items()
                    },
                    'num_warps': cfg.num_warps,
                    'num_stages': cfg.num_stages,
                }
                for cfg in choices
            ],
        })
    return result
