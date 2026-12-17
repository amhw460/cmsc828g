#!/usr/bin/env python3
"""
Sharded, crash-resumable fusion-partition dataset collector for TorchInductor.

Launched across multiple A100 GPUs by run_lambda.sh. For each assigned program:
  1. Spawns an isolated worker subprocess with both a hard timeout and a stall
     timeout (watching file mtimes) so a Triton hang or CUDA OOM never kills the shard.
  2. Samples fusion partitions in order: attempt 0 = stock Inductor baseline,
     attempt 1 = unfused, attempt 2+ = random legal merges under relaxed heuristics.
  3. Verifies numerical correctness vs. eager CPU reference, benchmarks whole-graph
     latency with CUDA Graph replay, and records per-kernel CUPTI timings + pre-fusion IR.
  4. Uses a round-robin min-heap over programs so every model gets fair GPU time
     before any single slow model eats the shard budget.
"""

from __future__ import annotations

import argparse, collections, copy, csv, gc, gzip, hashlib, heapq, importlib.metadata, inspect, json, math, os, random, signal, subprocess, sys, time, traceback
from pathlib import Path

from fusion_policy import FusionCapture, digest

SCHEMA = 'inductor-fusion-config-v1'
_STOP = False


def atomic_json(path, value):
    """Write JSON atomically via temp file + rename so crashes never corrupt state files."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def append_json(path, value):
    """Append one JSONL record and fsync immediately."""
    with Path(path).open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n'); stream.flush(); os.fsync(stream.fileno())


def records(path, repair=False):
    """Read a JSONL file; if repair=True, safely truncate a half-written trailing line after a hard kill."""
    path = Path(path)
    if not path.exists():
        return []
    lines, result, valid_bytes = path.read_bytes().splitlines(keepends=True), [], 0
    for i, line in enumerate(lines):
        if not line.strip():
            valid_bytes += len(line); continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if not repair or i != len(lines) - 1:
                raise
            path.with_suffix('.partial').write_bytes(line)
            with path.open('r+b') as stream:
                stream.truncate(valid_bytes)
            break
        result.append(row); valid_bytes += len(line)
    if repair and path.exists() and path.stat().st_size and not path.read_bytes().endswith(b'\n'):
        with path.open('ab') as stream:
            stream.write(b'\n')
    return result


def read_json(path, default=None):
    """Read a JSON file if it exists, otherwise return `default`."""
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def zipped_json(path, value):
    """Atomically write gzip-compressed JSON (used for pre-fusion IR dumps and FX node logs)."""
    temp = Path(str(path) + '.tmp')
    with gzip.open(temp, 'wt') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
    temp.replace(path)


def code_hash():
    """Hash all *fusion*.py files in src/ so resuming refuses to mix incompatible collector code."""
    root = Path(__file__).parent
    return digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*fusion*.py'))})


def environment():
    """Capture GPU, CUDA/cuDNN driver, PyTorch/Triton versions, and Inductor config for reproducibility."""
    import numpy, torch, triton
    from torch._inductor import config, scheduler
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; run this on a GPU instance')
    try:
        driver = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True, text=True, check=False).stdout.strip().splitlines()
    except FileNotFoundError:
        driver = ['not_recorded_nvidia_smi_unavailable']
    props = torch.cuda.get_device_properties(0)
    packages = sorted({(d.metadata.get('Name', 'unknown'), d.version) for d in importlib.metadata.distributions()})
    cfg_copy = config.get_config_copy() if hasattr(config, 'get_config_copy') else config._config
    return {
        'python': sys.version, 'torch': torch.__version__, 'triton': triton.__version__, 'numpy': numpy.__version__,
        'cuda_build': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), 'nvidia_driver_versions': sorted(set(driver)),
        'gpu': props.name, 'gpu_memory_bytes': props.total_memory, 'compute_capability': [props.major, props.minor],
        'multiprocessor_count': props.multi_processor_count,
        'inductor_config': {k: repr(v) for k, v in sorted(cfg_copy.items()) if not k.startswith('trace.')},
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'torch_threads': int(os.environ.get('OMP_NUM_THREADS', '4')),
        'os': list(os.uname()), 'packages': packages,
        'scheduler_file_sha256': hashlib.sha256(Path(inspect.getfile(scheduler)).read_bytes()).hexdigest(),
        'compiler_policy': {k: getattr(config, k, None) for k in ['aggressive_fusion', 'max_fusion_size', 'epilogue_fusion', 'epilogue_fusion_first', 'max_autotune']},
        'tf32_matmul': torch.backends.cuda.matmul.allow_tf32, 'tf32_cudnn': torch.backends.cudnn.allow_tf32,
        'cudnn_benchmark': torch.backends.cudnn.benchmark, 'inductor_cudagraphs': False,
    }


def environment_key(env):
    """Hash the hardware/software environment (ignoring hostname and GPU slot) to catch mismatched resumes."""
    return digest({k: v for k, v in env.items() if k not in {'os', 'cuda_visible_devices'}} | {'os_release': env['os'][2], 'machine': env['os'][4]})


def seed_for(seed, program_id, attempt):
    """Deterministic per-(program, attempt) RNG seed so resumed shards reproduce exact rollouts."""
    return int(digest([seed, program_id, attempt])[:16], 16)


def save_program_state(out, state, rows):
    """Update state.json with unique/valid config counts and status histogram."""
    latest = {r['configuration_id']: r for r in rows if r.get('configuration_id')}
    state.update(unique_configs=len(latest), valid_configs=sum(r.get('status') == 'passed' for r in latest.values()), status_counts=dict(collections.Counter(r.get('status') for r in latest.values())), updated_unix=time.time())
    atomic_json(out / 'state.json', state)


def run_worker(args):
    """
    Subprocess worker for one program visit: captures the FX graph once, then
    loops over fusion attempts until `max_configs`, `program_seconds`, OOM, or
    `duplicate_patience` is reached. Writes every trial to trials.jsonl + IR gzip.
    """
    import torch, torch._dynamo
    from torch._inductor import config, metrics
    from torch._inductor.compile_fx import compile_fx
    from fusion_workload import load_workload, capture_workload, describe, assert_close
    from benchmark_fusions import benchmark, profile_kernels, selected_launch_configs

    request = read_json(args.worker)
    row, settings, out, corpus = request['row'], request['settings'], Path(request['out']), Path(request['corpus'])
    out.mkdir(parents=True, exist_ok=True)
    state = read_json(out / 'state.json', {'next_attempt': 0, 'visits': 0, 'duplicate_attempts': 0})
    journal = records(out / 'trials.jsonl', repair=True)
    seen = {r['configuration_id'] for r in journal if r.get('configuration_id')}
    start, soft_deadline = time.monotonic(), time.monotonic() + settings['program_seconds']
    stage, active = 'initialization', {'program_id': row['id'], 'stage': 'initialization'}
    atomic_json(out / 'active.json', active)
    state.update(terminal=False, stop_reason=None)

    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    torch._dynamo.config.suppress_errors = False
    config.triton.cudagraphs = False
    torch.backends.cudnn.benchmark = False

    try:
        # Relax numerical tolerances for bf16/fp16 where fusion reorders low-precision reductions
        prec = row.get('precision', 'fp32')
        eff_rtol = max(settings['rtol'], 5e-2) if prec == 'bf16' else (max(settings['rtol'], 2e-2) if prec == 'fp16' else settings['rtol'])
        eff_atol = max(settings['atol'], 1e-1) if prec == 'bf16' else (max(settings['atol'], 2e-2) if prec == 'fp16' else settings['atol'])

        stage = 'load'; atomic_json(out / 'active.json', active | {'stage': stage})
        model, call_args, call_kwargs = load_workload(row, corpus, settings['input_seed'])
        stage = 'capture_and_eager_validation'; atomic_json(out / 'active.json', active | {'stage': stage})
        with torch.no_grad():
            gm, inputs, reference = capture_workload(model, call_args, call_kwargs, eff_rtol, eff_atol)

        graph_key = digest({'code': gm.code, 'graph': str(gm.graph), 'inputs': describe(inputs), 'program_id': row['id'], 'source_sha256': row['file_sha256'], 'input_seed': settings['input_seed'], 'run_key': request['run_key']})
        program_path = out / 'program.json'
        previous = read_json(program_path)
        if previous and previous['program_key'] != graph_key:
            raise RuntimeError('Captured graph/input identity changed; refusing to mix measurements')
        if not previous:
            atomic_json(program_path, {'schema': SCHEMA, 'program_key': graph_key, 'source': row, 'split': request['split'], 'input_seed': settings['input_seed'], 'inputs': describe(inputs), 'fx_code': gm.code, 'fx_graph': str(gm.graph), 'label_scope': 'whole_compiled_FX_graph', 'measurement_unix': time.time(), 'hostname': os.uname().nodename, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')})
            fx_nodes = [{'name': n.name, 'op': n.op, 'target': str(n.target), 'args': str(n.args), 'kwargs': str(n.kwargs), 'example_value': describe(n.meta['example_value'], include_storage=False) if 'example_value' in n.meta else None} for n in gm.graph.nodes]
            zipped_json(out / 'fx_nodes.json.gz', fx_nodes)

        consecutive_duplicates, first_trial = state.get('consecutive_duplicates', 0), True
        with torch.no_grad():
            while len(seen) < settings['max_configs']:
                if not first_trial and time.monotonic() >= soft_deadline:
                    state['stop_reason'] = 'visit_time_budget'; break
                attempt = state['next_attempt']; state['next_attempt'] = attempt + 1
                # Attempt 0 = stock Inductor, 1 = unfused, 2+ = random legal fusion schedules
                kind = 'baseline' if attempt == 0 else 'scheduler_unfused' if attempt == 1 else 'random'
                trial_seed = seed_for(settings['seed'], row['id'], attempt)
                active = {'program_id': row['id'], 'attempt': attempt, 'policy': kind, 'seed': trial_seed, 'stage': 'compile', 'split': request['split']}
                atomic_json(out / 'active.json', active); first_trial = False

                def on_partition(record):
                    artifact = out / (record['configuration_id'] + '.ir.json.gz')
                    zipped_json(artifact, record)
                    atomic_json(out / 'active.json', active | {'configuration_id': record['configuration_id'], 'ir_file': artifact.name})

                relax = bool(settings.get('relax_heuristics', False))
                capture = FusionCapture(kind, trial_seed, graph_key, seen, on_partition, relax_heuristics=relax)
                trial = {'schema': SCHEMA, 'program_id': row['id'], 'split': request['split'], 'attempt': attempt, 'search_seed': trial_seed, 'policy': kind, 'status': 'compile_error', 'latency_ms': None, 'label_scope': 'whole_compiled_FX_graph', 'output_correctness_comparison_performed': False, 'measurement_unix': time.time(), 'hostname': os.uname().nodename, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
                t0, compiled, output = time.monotonic(), None, None
                try:
                    fresh = torch.fx.GraphModule(gm, copy.deepcopy(gm.graph))
                    metrics.reset()
                    patches = {'triton.cudagraphs': False}
                    if relax and kind != 'baseline':
                        patches.update({'aggressive_fusion': True, 'max_fusion_size': 256})
                    with capture.installed():
                        compiled = compile_fx(fresh, inputs, config_patches=patches)
                        output = compiled(*inputs); torch.cuda.synchronize()
                    trial['compile_and_first_execution_seconds'] = time.monotonic() - t0
                    if capture.scheduler_calls != 1 or capture.record is None:
                        raise RuntimeError('No scheduler graph was compiled; no fusion sample to label')
                    assert_close(output, reference, eff_rtol, eff_atol); del output
                    trial.update(output_correctness_comparison_performed=True, status='benchmark_error')
                    atomic_json(out / 'active.json', read_json(out / 'active.json') | {'stage': 'benchmark'})
                    trial.update(benchmark(compiled, inputs, settings['warmup'], settings['repeats'], settings['iterations'], use_cudagraph=not settings.get('no_cudagraphs', False)))
                    trial.update(generated_kernel_count=getattr(metrics, 'generated_kernel_count', None), defined_kernels=list(capture.defined_kernels), kernel_launch_configs=selected_launch_configs(capture.module))
                    try:
                        kprof = profile_kernels(compiled, inputs, iterations=max(5, settings['iterations'] // 2))
                        trial.update(kprof)
                        trial['status'] = 'profile_empty_triton' if ((trial['generated_kernel_count'] or 0) > 0 and kprof.get('triton_kernel_count_profiled', 0) == 0) else 'passed'
                    except Exception as prof_exc:
                        trial.update(per_kernel_triton_timings_performed=False, kernel_profile_error=f'{type(prof_exc).__name__}: {prof_exc}', status='profile_error')
                    if capture.code is not None:
                        code_file = out / (capture.record['configuration_id'] + '.wrapper.py.gz')
                        with gzip.open(code_file, 'wt') as stream:
                            stream.write(capture.code)
                        trial['generated_code_file'] = code_file.name
                except Exception as exc:
                    if capture.duplicate:
                        consecutive_duplicates += 1
                        state['consecutive_duplicates'] = consecutive_duplicates
                        state['duplicate_attempts'] = state.get('duplicate_attempts', 0) + 1
                        save_program_state(out, state, journal)
                        if consecutive_duplicates >= settings['duplicate_patience']:
                            state.update(terminal=True, stop_reason='duplicate_patience_not_proof_of_exhaustion'); break
                        continue
                    trial.update(error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
                    if isinstance(exc, AssertionError):
                        trial['status'] = 'correctness_error'
                    if 'out of memory' in str(exc).lower():
                        trial['status'] = 'out_of_memory'
                    if capture.record is None:
                        append_json(out / 'errors.jsonl', trial); state.update(terminal=True, stop_reason='pre_scheduler_compile_error'); break
                finally:
                    output = None; del compiled, capture.module; gc.collect(); torch.cuda.empty_cache()

                if capture.record:
                    rec = capture.record
                    trial.update(configuration_id=rec['configuration_id'], partition=rec['partition'], scheduler_group_count=rec['scheduler_group_count'], stock_initial_candidate_count=rec.get('stock_initial_candidate_count'), relaxed_initial_candidate_count=rec.get('relaxed_initial_candidate_count'), ir_file=rec['configuration_id'] + '.ir.json.gz', trial_wall_seconds=time.monotonic() - t0)
                    append_json(out / 'trials.jsonl', trial); journal.append(trial); seen.add(rec['configuration_id'])
                    consecutive_duplicates = state['consecutive_duplicates'] = 0
                    save_program_state(out, state, journal)
                    print(f"{row['symbol']} configs={len(seen)} status={trial['status']} latency_ms={trial['latency_ms']}", flush=True)
                    if rec['initial_candidate_count'] == 0 and ((not relax) or (kind != 'baseline')):
                        state.update(terminal=True, stop_reason='no_scheduler_fusion_choices'); break
                    if trial['status'] == 'out_of_memory':
                        state.update(terminal=True, stop_reason='out_of_memory'); break
            if len(seen) >= settings['max_configs']:
                state.update(terminal=True, stop_reason='configuration_ceiling')
    except Exception as exc:
        append_json(out / 'errors.jsonl', {'stage': stage, 'error_type': type(exc).__name__, 'error': str(exc), 'traceback': traceback.format_exc()})
        state.update(terminal=True, stop_reason=stage + '_error')
    state['visit_wall_seconds'] = time.monotonic() - start
    save_program_state(out, state, journal)
    (out / 'active.json').unlink(missing_ok=True)


def stop_handler(signum, frame):
    """Graceful SIGINT/SIGTERM handler so the shard finishes its current state write before exiting."""
    global _STOP
    _STOP = True


def _latest_progress_mtime(watch_dir):
    """Return the most recent mtime among active.json, state.json, and trials.jsonl to detect hung workers."""
    if watch_dir is None:
        return 0.0
    latest = 0.0
    for name in ('active.json', 'state.json', 'trials.jsonl'):
        try:
            latest = max(latest, (Path(watch_dir) / name).stat().st_mtime)
        except FileNotFoundError:
            pass
    return latest


def _clear_compiler_caches():
    """Wipe per-shard Inductor/Triton cache dirs between programs so /tmp doesn't fill up over a 10h run."""
    import shutil
    for var in ('TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR'):
        val = os.environ.get(var)
        if val and Path(val).is_dir():
            for child in Path(val).iterdir():
                try:
                    shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)
                except OSError:
                    pass


def launch(command, log, timeout, stall_timeout=None, watch_dir=None):
    """Run a subprocess in its own process group with hard wall timeout and optional progress-based stall timeout."""
    started = last_progress = time.monotonic()
    last_mtime = _latest_progress_mtime(watch_dir)
    with Path(log).open('a') as stream:
        proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        while proc.poll() is None:
            now = time.monotonic()
            if stall_timeout is not None and watch_dir is not None:
                cur_mtime = _latest_progress_mtime(watch_dir)
                if cur_mtime > last_mtime:
                    last_mtime, last_progress = cur_mtime, now
            stalled = stall_timeout is not None and watch_dir is not None and (now - last_progress) >= stall_timeout
            if _STOP or (now - started) >= timeout or stalled:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL); proc.wait()
                return proc.returncode, ('interrupted' if _STOP else ('worker_stall_timeout' if stalled else 'worker_timeout'))
            time.sleep(0.2)
        return proc.returncode, None


def select_rows(corpus, splits):
    """Load manifest.jsonl + split JSONLs and verify 1-to-1 coverage and manifest sha256 match."""
    rows = records(corpus / 'manifest.jsonl')
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate source IDs')
    if read_json(splits / 'split_info.json')['source_manifest_sha256'] != hashlib.sha256((corpus / 'manifest.jsonl').read_bytes()).hexdigest():
        raise ValueError('Split source manifest hash mismatch')
    assignments = {}
    for split in ('train', 'validation', 'test'):
        for row in records(splits / (split + '.jsonl')):
            if row['id'] in assignments:
                raise ValueError('Overlapping splits')
            assignments[row['id']] = split
    if set(assignments) != set(ids):
        raise ValueError('Splits do not cover exactly the selected corpus')
    return rows, assignments


def summary(out, states, total, visits, started):
    """Write shard-level summary.json with visited/terminal counts and stop-reason breakdown."""
    value = {
        'schema': SCHEMA, 'selected_programs': total, 'visited_programs': len(states),
        'terminal_programs': sum(bool(s.get('terminal')) for s in states.values()),
        'unique_configurations': sum(s.get('unique_configs', 0) for s in states.values()),
        'valid_runtime_samples': sum(s.get('valid_configs', 0) for s in states.values()),
        'visits_this_invocation': visits, 'invocation_wall_seconds': time.monotonic() - started,
        'stop_reasons': dict(collections.Counter(s.get('stop_reason') for s in states.values())),
    }
    atomic_json(out / 'summary.json', value)
    return value


def run(args):
    """Shard coordinator: locks output dir, probes GPU env, and round-robins workers until budget/completion."""
    import fcntl
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    lock = (out / '.writer.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop_handler)

    corpus, splits = args.corpus.resolve(), args.splits.resolve()
    rows, assignments = select_rows(corpus, splits)
    if args.program_id:
        rows = [r for r in rows if r['id'] in set(args.program_id)]
        if len(rows) != len(set(args.program_id)):
            raise ValueError('Unknown --program-id')
    if out == corpus or out.is_relative_to(corpus) or corpus.is_relative_to(out):
        raise ValueError('Corpus and output must be separate')
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError('Invalid shard index/count')

    effective_worker_timeout = max(args.worker_timeout, args.program_seconds + args.stall_timeout)
    settings = {k: getattr(args, k) for k in ('max_configs', 'program_seconds', 'worker_timeout', 'stall_timeout', 'seed', 'input_seed', 'duplicate_patience', 'warmup', 'repeats', 'iterations', 'rtol', 'atol', 'relax_heuristics', 'no_cudagraphs')}
    settings['worker_timeout'] = effective_worker_timeout
    config = {'schema': SCHEMA, 'settings': settings, 'code_sha256': code_hash(), 'manifest_sha256': hashlib.sha256((corpus / 'manifest.jsonl').read_bytes()).hexdigest(), 'assignments_sha256': digest(assignments), 'num_shards': args.num_shards, 'shard_index': args.shard_index, 'program_ids': args.program_id}

    ordered = sorted(rows, key=lambda r: r['id'])
    rows = [r for i, r in enumerate(ordered) if i % args.num_shards == args.shard_index]
    random.Random(args.seed).shuffle(rows)

    log_dir = out / 'logs'; log_dir.mkdir(exist_ok=True)
    probe = out / 'environment-current.json'
    code, reason = launch([sys.executable, __file__, '--probe', str(probe)], log_dir / 'environment.log', 120)
    if code or reason:
        raise RuntimeError('Environment probe failed; inspect logs/environment.log')
    env = read_json(probe)
    config['environment_key'] = environment_key(env)
    existing = read_json(out / 'config.json')
    if existing is not None and existing != config:
        raise ValueError('Code, compiler, corpus or search settings changed; use a new output directory')
    if existing is None:
        atomic_json(out / 'config.json', config); atomic_json(out / 'environment.json', env)
    config_key = digest(config)

    # Round-robin min-heap over programs so every model gets fair GPU time before any single model hogs the shard
    states, queue, by_id = {}, [], {r['id']: r for r in rows}
    for index, row in enumerate(rows):
        state = read_json(out / 'programs' / row['id'] / 'state.json')
        if state:
            states[row['id']] = state
        if not state or not state.get('terminal'):
            heapq.heappush(queue, (state.get('visits', 0) if state else 0, index, row['id']))

    visits, start, deadline = 0, time.monotonic(), time.monotonic() + args.total_hours * 3600
    while queue and not _STOP and time.monotonic() < deadline:
        count, index, pid = heapq.heappop(queue)
        program_out = out / 'programs' / pid; program_out.mkdir(parents=True, exist_ok=True)
        request_path = program_out / 'request.json'
        atomic_json(request_path, {'row': by_id[pid], 'settings': settings, 'corpus': str(corpus), 'out': str(program_out), 'split': assignments[pid], 'run_key': config_key})
        remaining = deadline - time.monotonic()
        if remaining < 5:
            break
        code, reason = launch([sys.executable, __file__, '--worker', str(request_path)], log_dir / (pid + '.log'), min(effective_worker_timeout, remaining), stall_timeout=args.stall_timeout, watch_dir=program_out)
        _clear_compiler_caches()
        state = read_json(program_out / 'state.json', {'next_attempt': 0})
        if code or reason:
            active = read_json(program_out / 'active.json', {})
            reason = reason or 'worker_crash'
            append_json(program_out / 'errors.jsonl', {'status': reason, 'exit_code': code, 'active': active})
            journal = records(program_out / 'trials.jsonl', repair=True)
            if active.get('configuration_id') and active['configuration_id'] not in {r.get('configuration_id') for r in journal}:
                aborted = active | {'schema': SCHEMA, 'status': reason, 'latency_ms': None, 'label_scope': 'whole_compiled_FX_graph'}
                append_json(program_out / 'trials.jsonl', aborted); journal.append(aborted)
            if reason == 'interrupted' or (reason == 'worker_timeout' and remaining <= effective_worker_timeout):
                state.update(terminal=False, stop_reason='invocation_deadline_or_interrupt')
            else:
                state.update(terminal=True, stop_reason=reason)
            if active.get('attempt') is not None:
                state['next_attempt'] = max(state.get('next_attempt', 0), active['attempt'] + 1)
            save_program_state(program_out, state, journal)

        state['visits'] = count + 1
        atomic_json(program_out / 'state.json', state)
        states[pid] = state; visits += 1
        stats = summary(out, states, len(rows), visits, start)
        print(f"programs visited={stats['visited_programs']}/{len(rows)} terminal={stats['terminal_programs']} valid_samples={stats['valid_runtime_samples']} last={by_id[pid]['symbol']} reason={state.get('stop_reason')}", flush=True)
        if not state.get('terminal'):
            heapq.heappush(queue, (count + 1, index, pid))

    stats = summary(out, states, len(rows), visits, start)
    stats['invocation_stop'] = 'interrupted' if _STOP else 'time_budget' if queue else 'all_programs_terminal'
    atomic_json(out / 'summary.json', stats)
    if args.export:
        export_csv(out)


def export_csv(out):
    """Flatten all passing trials in a shard into samples.csv with speedup vs. stock baseline."""
    out = Path(out)
    run_key = digest(read_json(out / 'config.json'))
    baseline, baseline_triton = {}, {}
    fields = [
        'program_id', 'split', 'configuration_id', 'policy', 'latency_ms', 'gpu_event_stdev_ms', 'relative_stdev',
        'noisy_timing', 'wall_median_ms', 'triton_total_ms', 'extern_total_ms', 'triton_fraction',
        'triton_kernel_count_profiled', 'triton_launch_count', 'triton_speedup_vs_baseline', 'scheduler_group_count',
        'generated_kernel_count', 'peak_allocated_bytes', 'compile_and_first_execution_seconds',
        'speedup_vs_baseline', 'ir_file', 'generated_code_file', 'run_key',
    ]
    with (out / 'samples.csv.tmp').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for program in sorted((out / 'programs').glob('*')):
            samples = records(program / 'trials.jsonl')
            for r in samples:
                if r.get('policy') == 'baseline' and r.get('status') == 'passed':
                    baseline[r['program_id']] = r['latency_ms']
                    if r.get('triton_total_ms') and r['triton_total_ms'] > 0:
                        baseline_triton[r['program_id']] = r['triton_total_ms']
            for r in samples:
                if r.get('status') != 'passed':
                    continue
                val = {k: r.get(k) for k in fields}
                val['run_key'] = run_key
                val['speedup_vs_baseline'] = baseline[r['program_id']] / r['latency_ms'] if r['program_id'] in baseline else None
                base_t, trit_t = baseline_triton.get(r['program_id']), r.get('triton_total_ms')
                val['triton_speedup_vs_baseline'] = (base_t / trit_t) if (base_t and trit_t and trit_t > 0) else None
                for key in ('ir_file', 'generated_code_file'):
                    if val[key]:
                        val[key] = str((program / val[key]).relative_to(out))
                writer.writerow(val)
    (out / 'samples.csv.tmp').replace(out / 'samples.csv')
    print(f"Exported {out / 'samples.csv'}", flush=True)


def main():
    """CLI entry point supporting coordinator mode, --worker subprocess mode, --probe, and --export-only."""
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument('--corpus', type=Path, default=root / 'data/unified-corpus')
    p.add_argument('--splits', type=Path, default=root / 'data/unified-splits')
    p.add_argument('--output', type=Path, default=root / 'results/fusion-search')
    p.add_argument('--max-configs', type=int, default=1000)
    p.add_argument('--program-seconds', type=float, default=20)
    p.add_argument('--worker-timeout', type=float, default=60)
    p.add_argument('--stall-timeout', type=float, default=240)
    p.add_argument('--total-hours', type=float, default=23)
    p.add_argument('--duplicate-patience', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--input-seed', type=int, default=0)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--iterations', type=int, default=20)
    p.add_argument('--rtol', type=float, default=1e-3)
    p.add_argument('--atol', type=float, default=1e-4)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--program-id', action='append')
    p.add_argument('--relax-heuristics', action='store_true')
    p.add_argument('--no-cudagraphs', action='store_true')
    p.add_argument('--export', action='store_true')
    p.add_argument('--export-only', action='store_true')
    p.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    p.add_argument('--probe', type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.probe:
        atomic_json(args.probe, environment())
    elif args.worker:
        run_worker(args)
    elif args.export_only:
        export_csv(args.output)
    else:
        for name in ('max_configs', 'program_seconds', 'worker_timeout', 'stall_timeout', 'total_hours', 'duplicate_patience', 'repeats', 'iterations'):
            if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
                p.error('--' + name.replace('_', '-') + ' must be positive')
        if args.warmup < 0 or args.rtol < 0 or args.atol < 0:
            p.error('Warmup and tolerances must be nonnegative')
        run(args)


if __name__ == '__main__':
    main()
