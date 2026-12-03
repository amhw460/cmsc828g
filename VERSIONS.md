# Project versions

Updated: 2026-12-02

## Compile-check baseline (completed)

These versions describe the cluster environment that produced the existing
compilation results. They are observed versions, not a complete environment lockfile.

| Component | Recorded version / value |
| --- | --- |
| Python | 3.10.10 |
| PyTorch | 2.0.1 |
| PyTorch CUDA build (`torch.version.cuda`) | 12.3 |
| Triton | 2.0.0 |
| NumPy | 1.26.2 |
| Backend | TorchInductor (`backend="inductor"`) |
| Capture | `fullgraph=True` |
| Execution mode | evaluation forward pass, `torch.no_grad()` |
| GPU | NVIDIA A100-SXM4-40GB MIG 1g.5gb |
| GPU memory reported | 5,100,273,664 bytes |
| Cluster | UMD Zaratan |
| Account | `cmsc828-class` |
| Environment | `~/pytorch-cost-model-env` (system-site-packages overlay) |
| CUDA module | `cuda/12.3.0/gcc/11.3.0/zen2` |
| PyTorch module | `pytorch/2.0.1/gcc/11.3.0/openmpi/4.1.5/cuda/12.3.0/zen2` |

The NVIDIA driver version, exact OS release, cuDNN version and complete installed
package list were not recorded in the downloaded results. CUDA build version
above is not the NVIDIA driver version.

Evidence: `results/compilation/config.json`, `results/compilation/summary.json`
and `run_pilot.sbatch`. The run completed 8,568 entries with
7,474 passing. It did not collect runtime labels
or compare compiled outputs against eager outputs.

## Dataset and code provenance

| Item | Recorded version / identity |
| --- | --- |
| ParityBench upstream | `https://github.com/jansel/pytorch-jit-paritybench` |
| ParityBench commit | `c1c182cd3199f76051a8aa671b3202ebd2d1c064` |
| Compile-check script SHA-256 at run | `c5b7b082de33c19988c0ef545c224d989c6e9118454c34242f3bbf93d4fae6b2` |
| Input-present manifest SHA-256 | `9fde10139a602e4683efc295b7d978bb07eafe6667bcb3620102311763367f36` |
| Passing manifest SHA-256 | `c3f37ccb870695461e112403dc5f255123dc03f6061d998b2782e8b44b760385` |
| Split method | individual program ID, random shuffle, seed 42 |
| Train / validation / test | 5,979 / 747 / 748 |

Provenance records: `data/paritybench-passed/selection.json` and
`data/paritybench-splits/split_info.json`. ParityBench commit was checked against
`data/raw/paritybench` on 2026-12-02.

## Future collection runs

The fusion-data collection environment has not yet been selected or measured.
Do not assume current online PyTorch documentation describes this 2.0.1 baseline.
When changing compiler versions or hardware, append a new dated run section here,
retain this baseline, and save that run's package versions, driver, compiler
configuration, hardware details and source revision alongside its results.

## Fusion-data generator v1 (2026-12-02)

- Target remains the recorded PyTorch 2.0.1 / Triton 2.0.0 / A100 MIG cluster environment.
- Adapter source references: `pytorch/pytorch` tag `v2.0.1`,
  `torch/_inductor/scheduler.py`, `compile_fx.py`, and `graph.py`.
- Random search over scheduler-reachable partitions; cap 1,000 distinct
  configurations, including baseline and the scheduler-unfused variant.
- Per-visit soft budget: 20 seconds after imports. Worker hard limit: 60 seconds
  including startup. Per invocation collection budget: 23 hours.
- Original inputs, input seed 0; search seed 42; forward-only eval, no_grad.
- Timing: 3 warmup calls, 5 repeats of 20 calls, CUDA graphs disabled.
- Output checks: rtol=0.001, atol=0.0001, equal_nan=True.
- Every collection run writes `environment.json` (full installed-package list,
  loaded modules, driver, cuDNN, hardware, compiler configuration), `config.json`
  (code hash, source manifest/split hashes, search settings), and checks them
  before resume. Initial settings may be changed before a run; use a fresh
  output directory for changes after a run starts.
- Local checks use Python 3.12 / PyTorch 2.9.1 on CPU for FX capture only.
  They do not validate the 2.0.1 CUDA scheduler adapter. That integration check
  runs automatically at the start of the GPU batch job.
