"""Repeated batch timings of a complete compiled FX computation, not isolated kernels."""
import statistics
import time


def benchmark(call, inputs, warmup=3, repeats=5, iterations=20):
    import torch
    for _ in range(warmup):
        output = call(*inputs)
        del output
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()
    gpu_ms, wall_ms = [], []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record()
        for _ in range(iterations):
            output = call(*inputs)
            del output
        end.record()
        end.synchronize()
        wall_ms.append((time.perf_counter() - t0) * 1000 / iterations)
        gpu_ms.append(start.elapsed_time(end) / iterations)
    if any(not (0 < x < float('inf')) for x in gpu_ms):
        raise RuntimeError('Invalid GPU event timing')
    median = statistics.median(gpu_ms)
    return {'latency_ms': median, 'gpu_event_ms_per_call': gpu_ms,
            'gpu_event_min_ms': min(gpu_ms), 'gpu_event_max_ms': max(gpu_ms),
            'gpu_event_mean_ms': statistics.mean(gpu_ms),
            'gpu_event_stdev_ms': statistics.stdev(gpu_ms) if len(gpu_ms) > 1 else 0,
            'gpu_event_iqr_ms': sorted(gpu_ms)[3 * (len(gpu_ms) - 1) // 4] - sorted(gpu_ms)[(len(gpu_ms) - 1) // 4],
            'relative_stdev': (statistics.stdev(gpu_ms) / median) if len(gpu_ms) > 1 else 0,
            'noisy_timing': ((statistics.stdev(gpu_ms) / median) > 0.1) if len(gpu_ms) > 1 else False,
            'wall_ms_per_call': wall_ms, 'wall_median_ms': statistics.median(wall_ms),
            'allocated_before_bytes': allocated_before,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_increment_bytes': max(0, torch.cuda.max_memory_allocated() - allocated_before),
            'warmup_calls': warmup, 'repeats': repeats, 'calls_per_repeat': iterations,
            'timing_scope': 'whole_compiled_FX_graph',
            'timing_method': 'CUDA events around repeated calls; each observation is a batch mean',
            'cuda_graph_replay': False,
            'includes': 'all kernels and gaps in GPU timeline, including host dispatch gaps',
            'excludes': 'Dynamo capture, compilation, warmup, host-to-device input preparation',
            'isolated_kernel_timings_performed': False}


def selected_launch_configs(module, autotuner_class=None):
    """Read actual Triton launch choices after warmup/timing without additional tuning."""
    if module is None:
        return []
    if autotuner_class is None:
        from torch._inductor.triton_ops.autotune import CachingAutotuner
        autotuner_class = CachingAutotuner
    result = []
    for name, value in sorted(vars(module).items()):
        if not isinstance(value, autotuner_class):
            continue
        launchers = value.launchers
        choices = [launcher.config for launcher in launchers] if launchers else (value.configs or [])
        result.append({'wrapper_name': name, 'kernel_name': getattr(value.fn, '__name__', name),
                       'selected': len(launchers) == 1,
                       'configs': [{'kwargs': {k: v if isinstance(v, (str, int, float, bool, type(None))) else str(v)
                                              for k, v in cfg.kwargs.items()},
                                    'num_warps': cfg.num_warps, 'num_stages': cfg.num_stages}
                                   for cfg in choices]})
    return result
