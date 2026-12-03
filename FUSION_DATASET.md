# Fusion configuration dataset generation

This package generates measured **whole-configuration runtime labels** for the
7,474 ParityBench programs that passed the previous compilation check. It contains
the unchanged implementations, original constructor/input recipes, and the saved
train/validation/test assignments. Maximum: **1,000 distinct configurations per
program**, including the default and scheduler-unfused configurations.

The implementation targets **the existing PyTorch 2.0.1 / Triton 2.0.0 CUDA
cluster environment**. No full PyTorch source build is required: the Python
scheduler method is temporarily overridden inside an isolated worker process.
Installed PyTorch files are not edited.

## Start on Zaratan

Transfer `pytorch-cost-model-fusion.zip` from your Mac, then run on the login node:

```bash
python -m zipfile -e ~/pytorch-cost-model-fusion.zip ~/scratch
cd ~/scratch/pytorch-cost-model-fusion
sbatch run_fusion_search.sbatch
```

The batch script loads the same cluster modules and the existing
`~/pytorch-cost-model-env` environment. It runs one GPU worker at a time on the
A100 MIG allocation. Do not run dataset generation on the login node.

The job starts with an automatic GPU preflight: compile two distinct partitions
of a small reduction graph, check their outputs, and measure their runtimes.
If it passes, the same job proceeds directly to the entire corpus. If it fails,
the job exits with diagnostics instead of spending the allocation producing bad
labels. This is not a separate manual pilot or an additional approval step.

## Search and deadline policy

- All 7,474 source programs are selected by default; no source-program limit.
- Start with Inductor's default partition. Also try a partition with zero
  additional scheduler merges, followed by randomly selected legal merge
  sequences with varying merge counts.
- Candidates use the existing `get_possible_fusions`, `can_fuse`, and cycle
  checks. Updates preserve the bookkeeping in the 2.0.1 scheduler.
- Stop duplicate partitions before kernel code generation. Seed/attempt indices
  are saved so revisits do not restart the random sequence.
- **20 seconds soft budget per program visit**, after Torch imports and including
  loading/capture. An in-progress compile/benchmark may finish past this budget.
  At least one trial is allowed per visit to avoid starving slow-to-capture
  programs. **60 seconds hard limit including worker startup.**
- Give each program a visit before revisiting earlier programs. On restart,
  least-visited unfinished programs run first. This favors corpus coverage over
  spending all the time on a handful of large search spaces.
- **1,000 is a ceiling on unique configurations attempted**, including failed
  unique configurations; it is not a promise of 1,000 valid labels.
- Stop a program after 20 consecutive duplicate attempts. This is a practical
  saturation heuristic, **not proof that every legal partition was enumerated**.
- Collection stops after **23 hours per invocation**, leaving margin under the
  batch request's 24-hour limit. Resubmitting the same job resumes automatically.
  The generator can revisit programs over successive invocations until they hit
  their ceiling or another terminal condition.
- Stateful/mutating eager workloads, unstable outputs, capture/compile failures,
  correctness mismatches, timeouts and OOMs are retained as diagnostic records.
  They are not silently counted as successful runtime labels.

The starting graph is the scheduler's pre-fusion IR. Some operations have already
been inlined before this point, so zero scheduler merges is not one GPU kernel
per original PyTorch operation. The compiler's candidate policy includes
heuristic restrictions. This searches **scheduler-reachable configurations under
the recorded settings**, not every mathematically possible fusion in all of
PyTorch. Merge-sequence random search is not uniform sampling of partitions.

## Runtime label and metrics

Every successful unique configuration has the following information:

| Information | Saved fields/artifacts |
| --- | --- |
| Identity | Source program ID, original split, configuration hash, policy, seed, attempt |
| Workload | Original source/recipes; input shapes, strides, dtype, storage alias groups and offset; FX graph/code |
| Fusion configuration | Groups of pre-fusion scheduler nodes; merge history and merge budget |
| Kernel representation | Scheduler node types, loop IR, read/write dependencies, buffer metadata, and FX-origin names |
| Generated implementation | Compressed wrapper with Triton source; actual selected Triton block/tile kwargs, warp and stage counts after execution |
| Runtime target | `latency_ms`: median of repeated batch-mean CUDA event timings for the entire compiled FX graph |
| Measurement spread | Raw GPU event and wall-time observations, min/max/mean/stdev/IQR, relative stdev and a noisy flag (>10%) |
| Memory | PyTorch allocator memory before timing, peak allocated and peak increment; excludes memory outside that allocator |
| Compilation | Compile plus first-execution wall time, generated-kernel compiler counter (does not count external library launches) |
| Validation | Eager stability/state checks, per-configuration output comparison and error records |
| Provenance | Full installed packages, driver/cuDNN/CUDA/GPU, compiler settings, code/corpus/split hashes, host, timestamp, Slurm job ID |

The default timing protocol is 3 warmup calls and 5 repeats of 20 calls, with
CUDA graphs disabled. Each observation is **a batch average**, not an individual
invocation. CUDA event timing includes gaps in the device timeline, including
host dispatch gaps; it is not an isolated device-compute-only measurement. Wall
times include batch event handling and synchronization. Capture, compilation,
correctness checking and input transfer are outside the runtime label.

**This version does not emit isolated per-kernel runtime labels.** The training
instance is a fusion configuration of one program. It preserves kernel IR and
code, but the entire configuration's runtime must not be assigned to each kernel.
A per-kernel predictor like the original XLA paper requires a separate kernel
input/timing harness. This generator directly supports whole-configuration
prediction and within-program ranking.

## Output files and progress

```text
results/fusion-search/
  config.json                   # Immutable code/search/dataset/environment identity
  environment.json              # Initial allocation software/hardware inventory
  environment-current.json      # Most recent allocation inventory
  preflight.json                # Automatic GPU integration check receipt
  summary.json                  # Counts, stop reasons and collection progress
  samples.csv                   # Passed configurations, written at invocation end
  logs/<program-id>.log
  programs/<program-id>/
    program.json                # Original row, split, inputs, captured FX graph
    fx_nodes.json.gz
    trials.jsonl                # Successful and failed unique configuration attempts
    state.json                  # Next attempt, visit count, stopping condition
    errors.jsonl                # Program/capture/worker-level failures
    <configuration-id>.ir.json.gz
    <configuration-id>.wrapper.py.gz
```

For a whole run, use `samples.csv` as the numeric table, and load its IR/code
paths relative to `results/fusion-search`. `speedup_vs_baseline` is computed only
when a successful default baseline exists for the same program. Missing labels
remain missing, never zero. All configurations inherit their source program's
saved split, including on resume or across shards.

```bash
cat results/fusion-search/summary.json
squeue -u amahesh6
```

Individual measurements are flushed/fsynced as they complete. A worker crash or
job termination does not discard other completed configurations. A partial final
journal line is preserved separately and repaired on resume. Invalid middle
journal lines cause an error. A killed in-flight attempt is recorded without a
runtime label. Rerun **the same** `sbatch run_fusion_search.sbatch` to continue.
Completed terminal programs are skipped; partial unfinished programs are resumed.

To export completed samples without a GPU, after the job has stopped:

```bash
python src/run_fusion_search.py --export-only
```

## Changing budgets or using multiple nodes

Before starting, edit the CLI flags in `run_fusion_search.sbatch` if needed.
After a run starts, its code, compiler, source/split identity and search settings
are checked on resume; use a new `--output` directory for incompatible changes.
`--total-hours` is a per-invocation limit and can be changed without invalidating
existing samples.

For separate GPU allocations, deterministic source-program sharding is available
with `--num-shards N --shard-index I --output results/fusion-shard-I`. Keep N fixed
and use a separate output directory per shard. Do not benchmark multiple workers
on the same MIG device. No multi-node job is submitted by this package.

Compiler/Triton caches live in node-local temporary storage and are removed when
the batch job exits. Collected IR, generated code, timing records and diagnostics
remain in the results directory on scratch. Compiler caches are an optimization,
not part of the retained dataset. Ensure adequate result storage remains in the
class scratch quota as the dataset grows.

## Validation and implementation sources

Local validation covers seeded search and membership preservation, duplicate
short-circuiting, cycle filtering, recovery of partial journals, saved split
coverage, CSV filtering and baseline speedups, timing units/repeat counts, selected Triton launch-setting capture, child
process timeout handling, and real FX capture on local CPU PyTorch 2.9.1.

**The target PyTorch 2.0.1 CUDA integration has not been executed from this Mac.**
The automatic GPU preflight is the required runtime integration check and is
included in the same collection job. Passing local tests is not a claim that
cluster measurements have already been collected.

Upstream implementation inspected for the adapter:

- https://github.com/pytorch/pytorch/blob/v2.0.1/torch/_inductor/scheduler.py
- https://github.com/pytorch/pytorch/blob/v2.0.1/torch/_inductor/compile_fx.py
- https://github.com/pytorch/pytorch/blob/v2.0.1/torch/_inductor/graph.py

See `VERSIONS.md` for the existing compilation baseline and generator defaults.
