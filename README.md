# ParityBench Inductor compilation checks

This bundle contains all 8,568 selected implementations with their original
constructor and input recipes, plus a resumable checker and a full-corpus Slurm job.

The checker loads the extracted implementation, evaluates the supplied recipes,
moves the module and tensor inputs to the selected device, runs an eager forward
pass, and invokes `torch.compile(..., backend="inductor", fullgraph=True)` followed
by actual execution and CUDA synchronization. Full-graph capture is required;
eager fallback is disabled. The mode is eval/forward-only/no-grad, following the
initial inference-oriented check. Training/backward support is not tested.

No supplied source or recipe is rewritten. The three definitions in
`src/_input_helpers.py` are copied from the pinned original ParityBench helper
file. The result records whether a recipe uses `_mock_config` or `_mock_layer`;
some original recipes intentionally use placeholder layers. No evaluator-wide
monkey patches are applied to PyTorch.

## Install the bundle on Zaratan

Upload `paritybench-compile-check.zip` to your cluster home directory with scp.
On a login node with the previously configured Python environment loaded:

```sh
python -m zipfile -e ~/paritybench-compile-check.zip ~/scratch
cd ~/scratch/paritybench-compile-check
sbatch run_pilot.sbatch
```

`~/scratch` is the project scratch link supplied by the cluster. If it is not
present, locate your project's per-user scratch directory before extracting.
This bundle is small relative to the remaining class scratch quota; compiler
caches and logs will additionally grow as more workloads are checked.

The job loads the exact PyTorch 2.0.1 modules and your existing
`~/pytorch-cost-model-env`, which adds Triton 2.0.0. It requests a 5 GB A100 slice,
4 CPU cores, 16 GB CPU RAM, and 24 hours. It checks all 8,568 entries by default, with no dataset split. No model code is run on the login node.

## Results and interpretation

`compile-check-JOBID.out` shows progress. `results/compilation/` contains:

- `config.json`: compiler/device versions, mode, manifest and checker identity.
- `results.jsonl`: one record per completed check, appended and flushed each time.
- `summary.json`: counts for the selected scope, updated after every entry.
- `logs/`: environment and per-entry stdout/stderr.
- `cache/`: local Inductor and Triton compilation caches.

Statuses distinguish import, constructor, input, eager-execution, capture,
compile/execution, out-of-memory, timeout, worker-crash, and successful checks.
Compiler code generation happens lazily on the first compiled call, so compiler
and generated-code execution failures share a status; the traceback identifies
the cause. Check duration includes setup/import/compilation and is NOT a kernel
runtime label. Output correctness is not compared in this initial compatibility
pass. Different shapes, modes, devices or compiler versions may behave differently.

Out-of-memory on a 5 GB GPU, import failures, and timeouts are not proof that an
implementation is intrinsically invalid. These records allow targeted retries.
No failed entry is deleted from the source inventory. In particular, results on
the older cluster PyTorch module are preliminary and should not permanently
exclude programs from a later corpus using a newer pinned compiler version.

## Resume the full check

Run the same job again to skip completed checks and continue. A job killed by the
walltime limit leaves completed results intact. `--retry-failed` repeats failures.
The checker refuses to mix different compiler/device environments, changed source
manifests, or changed checker code in one results directory.

The default is `--limit 0`, meaning all entries. The historical filename
`run_pilot.sbatch` is retained for compatibility and now runs the entire corpus.
Each workload is processed in isolation, one at a time on the GPU; failures
are recorded and processing continues. Resubmit the job if its 24-hour walltime
ends before the corpus is complete.

CPU checks are available with `--device cpu --output results/cpu`; they establish
CPU-backend compatibility rather than GPU-backend compatibility.

## Local verification performed

The bundle was checked for Python 3.10 syntax, normal child-process execution,
timeout termination, and recovery from interrupted result writes. All 8,568
source files and full manifest records match the selected inventory. The full
corpus checker has not yet been executed on the cluster. The separate one-kernel
GPU/Inductor environment check was reported successful in the user's session.
