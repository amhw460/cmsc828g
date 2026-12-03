"""Check original ParityBench workloads with TorchInductor, one process per entry.

This is forward-only, eval-mode compatibility checking, not runtime benchmarking.
Original implementations and constructor/input expressions are never rewritten.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import traceback


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def environment(device):
    import numpy
    import torch
    result = {"python": sys.version.split()[0], "torch": torch.__version__,
              "cuda_build": torch.version.cuda, "numpy": numpy.__version__, "device": device}
    if device == "cuda":
        import triton
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Run inside a Slurm GPU allocation.")
        result.update(triton=triton.__version__, gpu=torch.cuda.get_device_name(0),
                      gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
    return result


def move(value, device):
    import torch
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [move(v, device) for v in value]
    if isinstance(value, tuple):
        values = [move(v, device) for v in value]
        return type(value)(*values) if hasattr(value, "_fields") else tuple(values)
    return value


def check_one(row, corpus, device):
    result = {"id": row["id"], "symbol": row["symbol"], "path": row["path"],
              "status": "worker_error", "stage": "import", "fullgraph": True,
              "mode": "eval_forward_no_grad", "timing_is_benchmark": False,
              "input_helper_names": [name for name in ("_mock_config", "_mock_layer")
                                     if any(name in x for x in row["input_spec_expressions"][:2])]}
    start = time.monotonic()
    try:
        import numpy as np
        import torch
        import torch._dynamo
        from _input_helpers import _mock_config, _mock_layer

        torch._dynamo.config.suppress_errors = False
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        torch.manual_seed(0)
        corpus = Path(corpus).resolve()
        source = (corpus / row["program_file"]).resolve()
        if not source.is_relative_to(corpus):
            raise ValueError("program_file leaves the corpus")
        code = source.read_bytes()
        if row.get("file_sha256") and hashlib.sha256(code).hexdigest() != row["file_sha256"]:
            raise ValueError("Implementation checksum mismatch")
        name = "cost_model_" + row["id"]
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        namespace = dict(vars(module))
        namespace.setdefault("torch", torch)
        namespace.setdefault("np", np)
        namespace.setdefault("_mock_config", _mock_config)
        namespace.setdefault("_mock_layer", _mock_layer)
        namespace.setdefault("MSELoss", torch.nn.MSELoss)

        result["stage"] = "constructor"
        init_args, init_kwargs = eval(row["input_spec_expressions"][0], namespace)()
        model = module.PROGRAM(*init_args, **init_kwargs)
        if not isinstance(model, torch.nn.Module):
            raise TypeError("Expected a module entrypoint")
        model.eval().to(device)

        result["stage"] = "inputs"
        args, kwargs = eval(row["input_spec_expressions"][1], namespace)()
        args, kwargs = move(args, device), move(kwargs, device)

        with torch.no_grad():
            result["stage"] = "eager"
            eager_output = model(*args, **kwargs)
            if device == "cuda":
                torch.cuda.synchronize()
            del eager_output
            result["stage"] = "compile_and_execute"
            compiled = torch.compile(model, backend="inductor", fullgraph=True)
            compiled_output = compiled(*args, **kwargs)
            if device == "cuda":
                torch.cuda.synchronize()
            del compiled_output
        result.update(status="passed", stage="finished")
    except Exception as exc:
        stage = result["stage"]
        error_name = type(exc).__name__
        if "OutOfMemory" in error_name or "out of memory" in str(exc).lower():
            status = "out_of_memory"
        elif stage == "compile_and_execute":
            status = "capture_error" if error_name == "Unsupported" else "compile_or_execution_error"
        else:
            status = stage + "_error"
        result.update(status=status, error_type=error_name, error=str(exc), traceback=traceback.format_exc())
    result["check_wall_seconds"] = round(time.monotonic() - start, 3)
    return result


def launch(command, log_path, timeout, child_env):
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   env=child_env, start_new_session=True)
        try:
            return process.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            return process.returncode, True
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise


def read_results(path):
    if not path.exists():
        return {}
    results = {}
    lines = path.read_text().splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            result = json.loads(line)
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
            # A killed write can leave a partial final line; preserve it for inspection.
            path.with_suffix(".partial").write_text(line)
            path.write_text("\n".join(lines[:index]) + "\n")
            break
        results[result["id"]] = result
    if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        with path.open("a") as stream:
            stream.write("\n")
    return results


def run(args):
    corpus, out = args.corpus.resolve(), args.output.resolve()
    if out == corpus or out.is_relative_to(corpus) or corpus.is_relative_to(out):
        raise ValueError("Corpus and results must be separate directories without nesting")
    rows = [json.loads(line) for line in (corpus / "manifest.jsonl").open() if line.strip()]
    if any(not isinstance(r.get("input_spec_expressions"), list) or len(r["input_spec_expressions"]) < 2 for r in rows):
        raise ValueError("This checker expects the original-input subset")
    if args.limit:
        rows = rows[:args.limit]
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    child_env = dict(os.environ)
    child_env.setdefault("OMP_NUM_THREADS", "4")
    child_env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    child_env["TORCHINDUCTOR_CACHE_DIR"] = str(out / "cache/inductor")
    child_env["TRITON_CACHE_DIR"] = str(out / "cache/triton")
    script = str(Path(__file__).resolve())
    with tempfile.TemporaryDirectory(prefix="probe-", dir=out) as temp:
        probe = Path(temp) / "environment.json"
        command = [sys.executable, script, "--probe", str(probe), "--device", args.device]
        code, timed_out = launch(command, out / "logs/environment.log", 180, child_env)
        if code or timed_out or not probe.is_file():
            raise RuntimeError(f"Environment check failed; inspect {out / 'logs/environment.log'}")
        metadata = json.loads(probe.read_text())
    config = {"environment": metadata, "fullgraph": True, "mode": "eval_forward_no_grad",
              "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "manifest_sha256": hashlib.sha256((corpus / "manifest.jsonl").read_bytes()).hexdigest()}
    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Environment, mode, or corpus changed; use a fresh --output directory")
    write_json(config_path, config)
    journal = out / "results.jsonl"
    previous = read_results(journal)
    pending = [r for r in rows if r["id"] not in previous or
               (args.retry_failed and previous[r["id"]]["status"] != "passed")]
    print(f"Selected {len(rows):,} workloads; {len(pending):,} checks pending. Device: {args.device}", flush=True)
    with journal.open("a", buffering=1) as stream:
        for index, row in enumerate(pending, 1):
            with tempfile.TemporaryDirectory(prefix="case-", dir=out) as temp:
                request, response = Path(temp) / "request.json", Path(temp) / "response.json"
                write_json(request, row)
                command = [sys.executable, script, "--worker", str(request), "--response", str(response),
                           "--corpus", str(corpus), "--device", args.device]
                log_path = out / "logs" / (row["id"] + ".log")
                started = time.monotonic()
                code, timed_out = launch(command, log_path, args.timeout, child_env)
                if response.is_file():
                    result = json.loads(response.read_text())
                else:
                    result = {"id": row["id"], "symbol": row["symbol"], "path": row["path"],
                              "status": "timeout" if timed_out else "worker_crash",
                              "exit_code": code, "check_wall_seconds": round(time.monotonic() - started, 3)}
                result["log_file"] = str(log_path.relative_to(out))
                stream.write(json.dumps(result) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                previous[row["id"]] = result
                print(f"[{index}/{len(pending)}] {row['symbol']}: {result['status']} ({result['check_wall_seconds']:.1f}s)", flush=True)
                counts = collections.Counter(previous[r["id"]]["status"] for r in rows if r["id"] in previous)
                write_json(out / "summary.json", {"selected": len(rows), "completed": sum(counts.values()),
                                                   "status_counts": dict(counts), "environment": metadata,
                                                   "runtime_benchmarking_performed": False,
                                                   "output_correctness_comparison_performed": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path(__file__).resolve().parents[1] / "data/paritybench")
    parser.add_argument("--output", type=Path, default=Path("results/compilation"))
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="First N entries; default 0 checks the entire manifest")
    parser.add_argument("--timeout", type=int, default=90, help="Per-entry wall-time limit, including import and compilation")
    parser.add_argument("--retry-failed", action="store_true", help="Repeat failed checks; otherwise resume by skipping completed entries")
    parser.add_argument("--probe", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--response", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.limit < 0 or args.timeout <= 0:
        parser.error("--limit must be nonnegative and --timeout positive")
    if args.probe:
        write_json(args.probe, environment(args.device))
    elif args.worker:
        write_json(args.response, check_one(json.loads(args.worker.read_text()), args.corpus, args.device))
    else:
        run(args)


if __name__ == "__main__":
    main()
