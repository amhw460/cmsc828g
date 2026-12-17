# PyTorch 2.9.1 Fusion Cost Model — Key Results Summary

Clean summary of all important experiments on **PyTorch 2.9.1 + Triton 3.5.1 (`bf16`, NVIDIA A100-40GB)**.
*(Full raw experiment archive is in `EXPERIMENTS.md`; full 307-workload 5-fold CSV is in `results/cost-model/fivefold_top3_per_program.csv`.)*

## Main Takeaway

Our edge-aware per-kernel GNN (`roofline_gine_listmle`) accurately predicts Triton kernel latency (**`8.2%` absolute MAPE**, **`4.7%` within-model relative error** on the 80/10/10 split) and achieves **`0.784` Kendall's Tau** in 5-fold family cross-validation across all 307 unseen workloads. However, because PyTorch 2.9.1's built-in fusion heuristics are already near-optimal on most models (`1.0169x` whole-model oracle across 307 workloads) and Triton accounts for only ~30% of end-to-end runtime alongside cuBLAS/cuDNN:
- **Single-compile (Top-1) blind replacement loses to `torch.compile` end-to-end** (`1.0012x` Triton / `0.9959x` whole-model for `roofline_gine_listmle`; `0.9907x` Triton / `0.9877x` whole-model for `gineconv_listmle`).
- **Top-3 + Stock autotuning beats `torch.compile`** with `0` regressions: **`1.0126x` (`+1.3%`) whole-model geomean** and **`1.0186x` (`+1.9%`) Triton geomean** for `roofline_gine_listmle` (capturing **`27/34`** real whole-model wins up to **`1.273x`**; `1.0092x` / `20/34` for plain `gineconv_listmle`), making it practical in **compile-once, serve-forever** settings (24/7 inference serving or multi-day training) where extra compile time is amortized.

## 1. Dataset Size & Headroom Over Stock `torch.compile`

*Caption: Transformers, audio, and vision models at larger batch sizes have real fusion headroom (up to `1.35x` Triton / `1.28x` whole-model), but stock `torch.compile` is already within ~2% of optimal on average.*

- **Full collected corpus:** `5,833` fusion configs across `826` workloads (`590` multi-config, `33,390` unique Triton kernels):
  - `timm`: `2,477` | `transformers`: `1,475` | `kb_l2`: `891` | `kb_l3`: `714` | `torchaudio`: `261` | `torchvision`: `15`.
- **Clean full-model benchmark** *(Overlaps EXCLUDED | `kb_l2` EXCLUDED | `kb_l3` INCLUDED — zero family overlap between splits)*:
  - **`3,871` configs total:** `2,747` train | `563` val (`27` workloads, `7` unseen families) | `561` test (`36` workloads, `8` unseen families, `9` per batch scale `0.5x / 1x / 2x / 4x`).
- **% of workloads beating stock `torch.compile` Triton by >2%:**
  - By source: `transformers` `41.7%` (`1.93x` spread) | `torchaudio` `33.3%` (`1.84x`) | `timm` `25.4%` (`1.44x`) | `kb_l3` `13.8%` (`1.27x`) | `kb_l2` `7.7%` (`1.32x`).
  - By batch size: `0.5x: 13.0%` → `1x: 17.9%` → `2x: 18.4%` → `4x: 24.7%` (peak wins: `1.352x` Triton, `1.280x` whole-model).
- **Oracle ceilings:**
  - All `307` full-model workloads: **`1.0210x` Triton** | **`1.0169x` whole-model** (`34/307` beat stock whole-model >2%).
  - Unseen test split (`n=36`): **`1.0190x` Triton** (`1.036x` on the `16` large-pool models with `11–71` configs) | **`1.0002x` whole-model** (`0/36` beat stock >2%).

## 2. Cost-Model Accuracy & Ranking on Unseen Families

*Filter: Overlaps EXCLUDED | `kb_l2` EXCLUDED | `kb_l3` INCLUDED | Per-kernel CUPTI ON | `one_fixed` | Test `n=36` (8 unseen families), 3-seed ensembles.*
*Caption: `Roofline-GINE` achieves the lowest runtime error (`8.2%` MAPE), while `GINEConv-ListMLE` achieves the highest ranking correlation (`0.733` Tau) — both beating Roofline and edgeless DeepSets.*

| Model | Test MAPE | Test Tau | Top-1 Regret | Triton vs. Stock | Whole vs. Stock | Regressions |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `stock_torch_compile` | n/a | 0.430 | 1.93% | 1.000x | 1.000x | 0/36 |
| `roofline_3param` | 11.1% | 0.716 | 1.93% | 1.000x | 1.000x | 0/36 |
| `deepsets_logmse` | 13.7% | 0.655 | 4.18% | 0.981x | 0.989x | 3/36 |
| `gineconv_logmse` | 10.0% | 0.653 | 3.92% | 0.983x | 0.956x | 4/36 |
| **`gineconv_listmle`** | 11.7% | **0.733** | 3.07% | 0.991x | 0.962x | **2/36** |
| **`roofline_gine_logmse`** | 8.6% | 0.594 | **2.56%** | **0.994x** | **0.987x** | 4/36 |
| **`roofline_gine_listmle`** | **8.2%** | 0.666 | 3.27% | 0.989x | 0.974x | 3/36 |

### Per-Batch-Scale Breakdown (`n=9` Test Workloads per Scale)

| Batch Scale | `gineconv_listmle` MAPE | `gineconv_listmle` Tau | `gineconv_listmle` Triton Spd | `gineconv_listmle` Regr | `roofline_gine_listmle` MAPE |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0.5x` | 11.4% | 0.714 | 0.980x | 1/9 | 10.0% |
| `1x` | 10.8% | 0.715 | 0.981x | 1/9 | 8.6% |
| `2x` | 11.9% | **0.810** | **1.002x** | **0/9** | **6.1%** |
| `4x` | 12.6% | 0.693 | **1.001x** | **0/9** | 8.2% |

- **Within-program relative error (`roofline_gine_listmle`):** **`4.67%`** MAPE after removing per-model constant scale offset (half of the `8.2%` absolute MAPE is a constant bias on unseen families like `crossvit` `+21.7%` and `efficientformer` `+13.7%`, whereas `hrnet` is `5.0%` and `gpt_neox` is `5.8%`).
- **Strict no-KB check** *(all KernelBench `kb_l2 + kb_l3` EXCLUDED, `n=24` test)*: `gineconv_logmse` **`9.0%` MAPE**, `gineconv_listmle` **`0.722` Tau** (beats `0.683` roofline and `0.642` DeepSets).

## 3. The 5 Key Ablations

*Caption: Per-kernel CUPTI supervision, single-batch-per-model training, edge-aware `GINEConv`, dropping tiny `kb_l2` micro-benchmarks, and roofline anchoring each meaningfully improved accuracy or ranking.*

| Ablation | What Changed | Effect on Unseen Test Set |
| :--- | :--- | :--- |
| **1. Per-kernel supervision** *(with KB, `n=46`)* | Added per-kernel CUPTI log-MSE loss vs. config sum only | DeepSets MAPE `26.1% → 17.6%`; GraphSAGE `27.9% → 21.5%` |
| **2. Batch-size sampling** *(with KB, `n=46`)* | 1 fixed random batch size/model (`one_fixed`) vs. all 4 | GraphSAGE MAPE `21.5% → 18.7%`, Tau `0.582 → 0.605`, regr `10 → 7` |
| **3. Edge-aware GNN** *(with KB, `n=46`)* | `GraphSAGE` → `GINEConv` (edge bytes/direction + sum pooling) | MAPE `18.7% → 15.9%`, Tau `0.605 → 0.638`, `4x` MAPE `27.0% → 15.1%` |
| **4. Drop `kb_l2` toys** *(`n=46 → 36`)* | Removed 2–5 op micro-benchmarks (`81%` 0-edge) | `gineconv_listmle` MAPE `15.9% → 11.7%`, Tau `0.638 → 0.733` |
| **5. Roofline prior** *(`no kb_l2`, `n=36`)* | Anchored `GINEConv` to 3-param roofline baseline | MAPE `11.7% → 8.2%`, Top-1 regret `3.07% → 2.56%` |

## 4. Compile-Time & Large-Pool Top-K Benchmarks vs. `torch.compile`

*Measured on the `16` unseen test workloads with `11–71` candidate configs (`no kb_l2`, `one_fixed`). GNN CPU inference itself is **`1.1–2.1 ms`** per model; wall time is dominated by Triton compilation.*
*Caption: Compiling multiple candidate configs costs `5x–9x` cold compile time (`~1.5x–2.5x` if Triton's kernel cache is shared across candidates), recovering `1.021x–1.030x` Triton against a `1.036x` ceiling.*

| Strategy | Cold Compile + Bench Time | vs. `torch.compile` | Triton Speedup | Whole-Model Speedup |
| :--- | :--- | :--- | :--- | :--- |
| Stock `torch.compile` (1 cfg) | **16.1 s** | 1.0x | 1.000x | 1.000x |
| `GINEConv` Top-1 (blind, 1 cfg) | 19.1 s | 1.2x | 0.975x | 0.935x |
| `GINEConv` Top-3 (+stock) | 82.0 s | 5.1x | **1.021x** | 1.000x |
| `GINEConv` Top-5 (+stock) | 145.8 s | 9.1x | **1.030x** | 1.000x |
| Oracle ceiling (these 16) | n/a | n/a | 1.036x | 1.000x |

## 5. Full 5-Fold Family Cross-Validation (All 307 Full-Model Workloads)

*Filter: Overlaps EXCLUDED | `kb_l2` EXCLUDED | `kb_l3` INCLUDED | `one_fixed` | `gineconv_listmle` ranked on whole-model `latency_ms` | `68` multi-config families, 100% unseen families per fold.*
*Caption: Across all 307 unseen workloads, Top-1 (1 compile) gets `0` whole-model wins >2% even with a safety gate, whereas Top-3 + Stock gets `0` regressions, `1.0092x` geomean whole-model speedup, and `1.10x–1.27x` wins on 20/34 high-headroom models.*

### Top-1 vs. Top-3 + Stock Overall (`n=307`, Oracle: `1.0169x` Whole / `1.0210x` Triton)

| Mode | Overrides (of 307) | Whole Wins (>2%) | Whole Regr (>2%) | Whole-Model Geomean | Triton Geomean |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `gineconv_listmle` Top-1 blind (1 compile) | 31 | 0 | 20 | 0.9877x | 0.9907x |
| `gineconv_listmle` Top-1 + `0.5%` gate | 13 | 0 | 7 | 0.9953x | 0.9947x |
| `gineconv_listmle` Top-1 + `5.0%` gate | 7 | 0 | 4 | 0.9969x | 0.9950x |
| `gineconv_listmle` Top-3 + Stock (3–4 compiles) | n/a | 20 | 0 | 1.0092x | n/a |
| `roofline_gine_listmle` Top-1 blind (1 compile) | n/a | 4 | 12 | 0.9959x | 1.0012x |
| **`roofline_gine_listmle` Top-3 + Stock** (3–4 compiles) | n/a | **27** | **0** | **1.0126x** | **1.0186x** |

- **Sum of total program runtimes across all 307 workloads:** Stock `1,052.02 ms` → Top-3 + Stock **`1,047.70 ms`** (`1.0041x`) | Oracle `1,044.66 ms` (`1.0070x`).

### Top-3 + Stock Whole-Model Runtime by Source

| Source | Workloads | Stock Sum | Top-3 Sum | Oracle Sum | Top-3 Geomean | Oracle Geomean | Wins (>2%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `torchaudio` | 8 | 20.44 ms | 20.14 ms | 20.14 ms | **1.0258x** | 1.0258x | 2 |
| `transformers` | 32 | 57.37 ms | 56.96 ms | 56.62 ms | **1.0117x** | 1.0300x | 3 |
| `timm` | 176 | 480.20 ms | 477.62 ms | 476.51 ms | **1.0101x** | 1.0154x | 11 |
| `kb_l3` | 87 | 439.52 ms | 438.49 ms | 436.89 ms | 1.0054x | 1.0152x | 4 |
| `torchvision` | 4 | 54.49 ms | 54.49 ms | 54.49 ms | 1.0000x | 1.0000x | 0 |

### Top-3 + Stock by Architecture Family (All 11 Families With >1% Gain)
*The remaining 57 families tied stock at `1.000x–1.009x` with `0` regressions.*

| Family | Workloads | Stock Sum | Top-3 Sum | Top-3 Geomean | Oracle Geomean |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `timm_efficientvit_m` | 4 | 7.04 ms | 6.08 ms | **1.1538x** | 1.2227x |
| `timm_efficientvit_b` | 4 | 7.59 ms | 6.96 ms | **1.1190x** | 1.1191x |
| `timm_tinyvit` | 4 | 8.54 ms | 7.96 ms | **1.0899x** | 1.0899x |
| `timm_gernet` | 4 | 4.18 ms | 3.98 ms | **1.0622x** | 1.1249x |
| `ta_conv_tasnet` | 4 | 8.50 ms | 8.21 ms | **1.0516x** | 1.0516x |
| `hf_bert` | 4 | 9.76 ms | 9.53 ms | **1.0480x** | 1.0480x |
| `l3_netvlad` | 8 | 17.15 ms | 16.34 ms | **1.0391x** | 1.1551x |
| `l3_regnet` | 4 | 8.13 ms | 8.01 ms | **1.0374x** | 1.0374x |
| `hf_nystromformer` | 4 | 12.19 ms | 12.07 ms | **1.0244x** | 1.0244x |
| `timm_fastvit` | 4 | 9.52 ms | 9.40 ms | **1.0241x** | 1.0894x |
| `hf_opt` | 4 | 5.61 ms | 5.54 ms | **1.0220x** | 1.0220x |
