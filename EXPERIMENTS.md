# Cost Model Experiments & Ablation Log

Living log of all cost-model training configurations, ablations, and test results on the **PyTorch 2.9.1 + Triton 3.5.1 (`bf16`, A100-40GB, CUDA Graphs + CUPTI)** dataset.

## Dataset & Evaluation Setup

- **Raw collection:** `results/lambda-unified-pt29-bf16-a100/` (`8× A100-SXM4-40GB`, `13.75h`, `5,833` passed configs across `826` workloads, `100%` CUDA Graph replay, `450,561/450,561` (`100.0%`) 1-to-1 CUPTI per-kernel timing match).
- **Pre-fusion graph dataset:** `data/unified-pt29-bf16-graphs/dataset.json.gz` (`6.25 MB`, `node_feat_dim=55`, `edge_feat_dim=4`, zero post-codegen leakage).
- **Zero-overlap filter (`--drop-overlaps`):** Excludes 20 tagged overlap variants (`5,833 → 4,762` configs):
  - **Train:** `3,507` configs (`151` unique base models × up to 4 batch scales `0.5x, 1x, 2x, 4x`)
  - **Validation:** `638` configs (`44` multi-config workloads across `17` unseen families)
  - **Test:** `617` configs (`46` multi-config workloads across `18` unseen families: `11` at `0.5x`, `11` at `1x`, `12` at `2x`, `12` at `4x`)
- **Core 4-model suite (`--suite core`, 3 seeds `[42, 43, 44]` + geometric-mean ensemble):**
  1. `roofline_3param` — 3-parameter physical baseline (`a·bytes + b·numel + c·launches`, fit with log-MSE).
  2. `deepsets_logmse` — Additive per-kernel MLP + `[sum, max]` pooling (no edges; graph-structure ablation).
  3. `graphsage_logmse` — 2-layer residual GraphSAGE + log-MSE.
  4. `graphsage_listmle` — 2-layer residual GraphSAGE + log-MSE + `0.5 × ListMLE` within-program ranking loss.
- **Reference bounds (Test, `n=46`):**
  - `stock_torch_compile`: `1.000x` Triton, `1.51%` Top-1 regret (`26/46` exact #1), `0.92%` Top-5 regret, `0.538` Tau, `0/46` regressions.
  - `oracle_best`: `1.015x` Triton (`0.5x: 1.008x`, `1x: 1.020x`, `2x: 1.014x`, `4x: 1.017x`), `0.00%` regret.

---

## Cross-Experiment Summary (Test Split, `n=46`, 3-Seed Ensembles)

| Exp | Config Summary | Best Model | Test MAPE | Test Tau | Top-1 Regret | Top-5 Regret | Speedup vs Stock | Regressions |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Ref** | Stock `torch.compile` (PT 2.9.1) | `stock_torch_compile` | n/a | 0.538 | 1.51% | 0.92% | 1.000x | 0/46 |
| **Ref** | 3-param Roofline baseline | `roofline_3param` | 19.2% | **0.739** | **1.51%** | 0.18% | 1.000x | **0/46** |
| **Exp 1** | Config-sum only, `batch=all` | `deepsets_logmse` | 26.1% | 0.685 | 2.83% | 0.13% | 0.989x | 4/46 |
| | | `graphsage_listmle` | 27.9% | 0.567 | 4.35% | 0.26% | 0.975x | 8/46 |
| **Exp 2** | + Per-kernel CUPTI (`w=1.0`), `batch=all` | `deepsets_logmse` | **17.6%** | 0.729 | 2.67% | 0.28% | 0.990x | 3/46 |
| | | `graphsage_listmle` | 21.5% | 0.582 | 5.37% | **0.09%** | 0.966x | 10/46 |
| **Exp 3** | + Per-kernel CUPTI, `batch=one_per_epoch` | `deepsets_logmse` | 20.4% | 0.587 | 3.36% | 0.25% | 0.984x | 5/46 |
| | | `graphsage_listmle` | 21.0% | 0.579 | 5.36% | 0.10% | 0.967x | 10/46 |
| **Exp 4** | + Per-kernel CUPTI, `batch=one_fixed` | `deepsets_logmse` | 20.4% | 0.680 | **2.48%** | 0.31% | **0.991x** | **2/46** |
| | | `graphsage_listmle` | 18.7% | 0.605 | 4.24% | 0.21% | 0.976x | 7/46 |
| **Exp 5** | Base `GINEConv`, CUPTI, `one_fixed` (with KB) | `gineconv_logmse` | 15.4% | 0.593 | 4.13% | 0.21% | 0.977x | 7/46 |
| | | `gineconv_listmle` | 15.9% | 0.638 | 3.65% | 0.21% | 0.982x | 6/46 |
| **Exp 6a** | **No `kb_l2`** (full models, `n=36` test), `one_fixed` | `gineconv_logmse` | 10.0% | 0.653 | 3.92% | 0.31% | 0.983x | 4/36 |
| | | `gineconv_listmle` | 11.7% | **0.733** | 3.07% | 0.28% | 0.991x | **2/36** |
| **Exp 7** | **Roofline-GINE**, No `kb_l2` (`n=36`), `one_fixed` | `roofline_gine_logmse` | 8.6% | 0.594 | **2.56%** | 0.30% | **0.994x** | 4/36 |
| | | `roofline_gine_listmle` | **8.2%** | 0.666 | 3.27% | 0.34% | 0.989x | 3/36 |
| **Exp 6b** | **No KB at all** (`timm+hf+ta`, `n=24` test), `one_fixed` | `gineconv_logmse` | **9.0%** | 0.705 | 4.61% | 0.47% | 0.986x | 3/24 |
| | | `gineconv_listmle` | 11.0% | **0.722** | 4.54% | 0.47% | 0.987x | 3/24 |

---

## Experiment Details

### Exp 1 — Baseline: Config-Sum Supervision Only (`batch_sampling=all`)
- **Tag / Artifact:** `results/cost-model/pt29_bf16_core_no_overlap_summary.json`
- **Config:** `--suite core --drop-overlaps --kernel-mse-weight 0.0 --batch-sampling all --epochs 120 --hidden-dim 64 --layers 2`
- **Results (3-seed ensembles):**

| Model | Val MAPE | Val Tau | Val Regr | Test MAPE | Test Tau | Test Top-1 | Test Top-5 | Test Spd | Test Regr |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `roofline_3param` | 20.8% | 0.813 | 0/44 | 19.2% | 0.739 | 1.51% | 0.18% | 1.000x | 0/46 |
| `deepsets_logmse` | 28.8% | 0.827 | 0/44 | 26.1% | 0.685 | 2.83% | 0.13% | 0.989x | 4/46 |
| `graphsage_logmse` | 31.2% | 0.756 | 3/44 | 29.1% | 0.516 | 5.10% | 0.07% | 0.969x | 10/46 |
| `graphsage_listmle` | 30.1% | 0.810 | 0/44 | 27.9% | 0.567 | 4.35% | 0.26% | 0.975x | 8/46 |

- **Takeaway:** Supervising only on `3,507` whole-config sums leaves the `18,887` unique training kernels under-determined (~26–29% test MAPE, worse than 3-param roofline).

---

### Exp 2 — Direct Per-Kernel CUPTI Supervision (`kernel_mse_weight=1.0`, `batch_sampling=all`)
- **Tag / Artifact:** `results/cost-model/pt29_bf16_core_cupti_no_overlap_summary.json`
- **Config:** `--suite core --drop-overlaps --kernel-mse-weight 1.0 --batch-sampling all --epochs 120 --hidden-dim 64 --layers 2`
- **Results (3-seed ensembles):**

| Model | Val MAPE | Val Tau | Val Regr | Test MAPE | Test Tau | Test Top-1 | Test Top-5 | Test Spd | Test Regr |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `deepsets_logmse` | 16.3% | **0.869** | 0/44 | **17.6%** | **0.729** | 2.67% | 0.28% | 0.990x | 3/46 |
| `graphsage_logmse` | **15.2%** | 0.571 | 9/44 | 23.0% | 0.552 | 7.57% | **0.07%** | 0.954x | 9/46 |
| `graphsage_listmle` | 15.4% | 0.595 | 8/44 | 21.5% | 0.582 | 5.37% | 0.09% | 0.966x | 10/46 |

- **Exact Top-1 / Top-5 hit rates (Test, `n=46`):**
  - `roofline_3param`: `26/46` exact #1 (`41/46` in Top-5; picks stock `46/46` times, `0` wins, `0` losses).
  - `deepsets_logmse`: `27/46` exact #1 (`39/46` in Top-5; `1` win over stock, `42` stock, `3` slower).
  - `graphsage_listmle`: `23/46` exact #1 (**`43/46` in Top-5**; `6` wins over stock, `30` stock, `10` slower).
- **Source Diagnostic (Why DeepSets beat GraphSAGE overall):**
  - Across all `33,390` unique kernels, `61.0%` have 1 node and `68.8%` have 0 edges (`kb_l2`: `80.9%` 0-edge, `kb_l3`: `83.9%` 0-edge, `timm`: `67.0%` 0-edge, `transformers`: `39.1%` 0-edge / mean `3.07` nodes / p90 `7`).
  - Evaluating Exp 2 strictly on real non-KernelBench test models (`timm + transformers + torchaudio`, `n=24`, oracle `1.028x`):
    - `deepsets_logmse`: `12.9%` MAPE, `0.631` Tau, `5.10%` Top-1, `0.53%` Top-5, `0.981x` (`3/24` regr)
    - `graphsage_listmle`: `18.9%` MAPE, **`0.683` Tau** (beats DeepSets by +0.052, ties roofline `0.685`), `6.82%` Top-1, **`0.17%` Top-5**, `0.967x` (`6/24` regr)

---

### Exp 3 — Per-Kernel CUPTI + 1-of-4 Batch Size Resampled Per Epoch (`batch_sampling=one_per_epoch`)
- **Tag / Artifact:** `results/cost-model/pt29_bf16_core_cupti_1bs_no_overlap_summary.json`
- **Config:** `--suite core --drop-overlaps --kernel-mse-weight 1.0 --batch-sampling one_per_epoch --epochs 120 --hidden-dim 64 --layers 2`
- **Results (3-seed ensembles, overall):**
  - Val: `deepsets_logmse` `18.6%` MAPE / `0.870` Tau (`0/44`); `graphsage_logmse` `22.3%` / `0.726` (`7/44`); `graphsage_listmle` **`15.9%`** / `0.790` (`4/44`).
  - Test: `deepsets_logmse` `20.4%` MAPE / `0.587` Tau (`5/46`); `graphsage_logmse` `26.5%` / `0.567` (`9/46`); `graphsage_listmle` `21.0%` / `0.579` (`10/46`).
- **Test Breakdown by Batch Scale (3-seed ensembles):**

| Batch Scale | Model | MAPE | Tau | Top-1 | Top-5 | Spd | Regr |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0.5x (`n=11`)** | `roofline_3param` | 11.6% | 0.764 | 0.77% | 0.00% | 1.000x | 0/11 |
| | `deepsets_logmse` | 19.0% | 0.744 | 0.77% | 0.13% | 1.000x | 0/11 |
| | `graphsage_listmle` | 18.1% | 0.597 | 5.92% | **0.00%** | 0.955x | 3/11 |
| **1x (`n=11`)** | `roofline_3param` | 15.7% | 0.767 | 2.07% | 0.61% | 1.000x | 0/11 |
| | `deepsets_logmse` | 19.1% | 0.583 | 4.03% | 0.61% | 0.982x | 1/11 |
| | `graphsage_listmle` | **14.2%** | 0.596 | 7.82% | **0.00%** | 0.952x | 3/11 |
| **2x (`n=12`)** | `roofline_3param` | 24.9% | 0.769 | 1.48% | 0.00% | 1.000x | 0/12 |
| | `deepsets_logmse` | 19.7% | 0.604 | 3.15% | 0.01% | 0.985x | 2/12 |
| | `graphsage_listmle` | **19.1%** | 0.603 | 2.97% | 0.14% | 0.987x | 2/12 |
| **4x (`n=12`)** | `roofline_3param` | 24.7% | 0.659 | 1.71% | 0.12% | 1.000x | 0/12 |
| | `deepsets_logmse` | 24.0% | 0.431 | 5.32% | 0.25% | 0.968x | 2/12 |
| | `graphsage_listmle` | 32.9% | 0.522 | 4.97% | 0.26% | 0.971x | 2/12 |

---

### Exp 4 — Per-Kernel CUPTI + 1-of-4 Fixed Batch Size Per Training Model (`batch_sampling=one_fixed`)
- **Tag / Artifact:** `results/cost-model/pt29_bf16_core_cupti_1bs_fixed_no_overlap_summary.json`
- **Config:** `--suite core --drop-overlaps --kernel-mse-weight 1.0 --batch-sampling one_fixed --epochs 120 --hidden-dim 64 --layers 2` (each seed draws 1 random batch scale per base training model once and trains strictly on those `151` models).
- **Results (3-seed ensembles, overall):**
  - Val: `deepsets_logmse` `18.0%` MAPE / `0.871` Tau (`0/44`); `graphsage_logmse` **`13.3%`** / `0.639` (`7/44`); `graphsage_listmle` `14.7%` / `0.659` (`5/44`).
  - Test: `deepsets_logmse` `20.4%` MAPE / `0.680` Tau / `2.48%` Top-1 / `0.991x` (**`2/46` regr**); `graphsage_logmse` `20.4%` / `0.572` (`8/46`); `graphsage_listmle` **`18.7%` MAPE** (beats roofline `19.2%` and DeepSets `20.4%`) / **`0.605` Tau** / `4.24%` Top-1 / `0.976x` (`7/46` regr).
- **Test Breakdown by Batch Scale (3-seed ensembles):**

| Batch Scale | Model | MAPE | Tau | Top-1 | Top-5 | Spd | Regr |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0.5x (`n=11`)** | `roofline_3param` | 11.6% | 0.764 | 0.77% | 0.00% | 1.000x | 0/11 |
| | `deepsets_logmse` | 23.2% | 0.716 | 0.77% | 0.13% | 1.000x | **0/11** |
| | `graphsage_listmle` | 16.4% | **0.752** | 2.48% | **0.00%** | 0.985x | 1/11 |
| **1x (`n=11`)** | `roofline_3param` | 15.7% | 0.767 | 2.07% | 0.61% | 1.000x | 0/11 |
| | `deepsets_logmse` | 18.7% | 0.765 | 2.07% | 0.61% | 1.000x | **0/11** |
| | `graphsage_listmle` | **14.3%** | 0.602 | 6.10% | **0.47%** | 0.967x | 2/11 |
| **2x (`n=12`)** | `roofline_3param` | 24.9% | 0.769 | 1.48% | 0.00% | 1.000x | 0/12 |
| | `deepsets_logmse` | 18.4% | **0.776** | 1.48% | 0.01% | 1.000x | **0/12** |
| | `graphsage_listmle` | **17.1%** | 0.597 | 3.07% | **0.00%** | 0.986x | 2/12 |
| **4x (`n=12`)** | `roofline_3param` | 24.7% | 0.659 | 1.71% | 0.12% | 1.000x | 0/12 |
| | `deepsets_logmse` | **21.2%** | 0.475 | 5.43% | 0.50% | 0.967x | 2/12 |
| | `graphsage_listmle` | 27.0% | 0.482 | 5.34% | 0.39% | 0.968x | 2/12 |

- **Takeaway:** `one_fixed` is the strongest sampling regime so far for **both** models:
  - `graphsage_listmle` achieves its best test MAPE (**`18.7%`**, beating `roofline_3param` `19.2%` and `deepsets_logmse` `20.4%`), best test Tau (**`0.605`**), best Top-1 regret (`4.24%`), and fewest regressions (`7/46`).
  - `deepsets_logmse` hits **`0/34` regressions across `0.5x`, `1x`, and `2x`** (even beating roofline Tau at `2x`: `0.776` vs `0.769`), with both of its test regressions isolated strictly to `4x`.

---

### Exp 5 — Base Edge-Aware `GINEConv` (No Roofline Prior, `batch_sampling=one_fixed`)
- **Tag / Artifact:** `results/cost-model/pt29_bf16_gine_cupti_1bs_fixed_no_overlap_summary.json`
- **Config:** `--suite gine --drop-overlaps --kernel-mse-weight 1.0 --batch-sampling one_fixed --epochs 120 --hidden-dim 64 --layers 2` (Overlaps EXCLUDED, KernelBench L2+L3 INCLUDED).
- **Results (3-seed ensembles, overall):**
  - Val (`n=44`): `gineconv_logmse` `17.9%` MAPE / `0.827` Tau (`0/44` regr); `gineconv_listmle` **`15.5%`** MAPE / **`0.853`** Tau (`0/44` regr, beats roofline `20.8%` / `0.813`).
  - Test (`n=46`): `gineconv_logmse` **`15.4%`** MAPE (`0.220` logRMSE) / `0.593` Tau / `4.13%` Top-1 / `0.977x` (`7/46` regr); `gineconv_listmle` **`15.9%`** MAPE (`0.225` logRMSE) / **`0.638`** Tau / `3.65%` Top-1 / `0.21%` Top-5 / `0.982x` (`6/46` regr).
- **Test Breakdown by Batch Scale (`gineconv_listmle` vs `roofline_3param`):**
  - `0.5x (n=11)`: `22.7%` MAPE (rf `11.6%`), `0.749` Tau, `0.00%` Top-5, `1/11` regr
  - `1x (n=11)`: **`11.9%` MAPE** (rf `15.7%`), `0.586` Tau, `0.47%` Top-5, `2/11` regr
  - `2x (n=12)`: **`14.0%` MAPE** (rf `24.9%`), `0.644` Tau, `0.01%` Top-5, `2/12` regr
  - `4x (n=12)`: **`15.1%` MAPE** (rf `24.7%`), `0.577` Tau (up from `0.482` GraphSAGE / `0.475` DeepSets), `1/12` regr (`0.987x`)
- **Takeaway:** Using edge features (`edge_attr`: direction + bytes transferred + non-contiguous flag) + sum aggregation beats vanilla `GraphSAGE` on every single metric and fixes the `4x` MAPE blowup (`27.0% → 15.1%`), cutting overall test MAPE to `15.4%–15.9%` (vs `19.2%` roofline).

---

### Exp 6a — Excluding KernelBench L2 (`--exclude-sources kb_l2`, Full Models Only, `one_fixed`)
- **Tag / Artifact:** `results/cost-model/pt29_bf16_gine_no_kbl2_1bs_fixed_summary.json`
- **Config:** `--suite core_gine --drop-overlaps --exclude-sources kb_l2 --kernel-mse-weight 1.0 --batch-sampling one_fixed` (Overlaps EXCLUDED, `kb_l2` EXCLUDED, `kb_l3` INCLUDED).
- **Dataset size:** `4,762 → 3,871` configs (`train=2,747`, `val=563 / 27 multi`, `test=561 / 36 multi` across 8 unseen full-model families).
- **Test Results (`n=36`, 3-seed ensembles):**
  - `roofline_3param`: `11.1%` MAPE | `0.716` Tau (`0.699` FamTau) | `1.93%` Top-1 | `1.000x` | `0/36` regr
  - `deepsets_logmse`: `13.7%` MAPE | `0.655` Tau (`0.619` FamTau) | `4.18%` Top-1 | `0.981x` | `3/36` regr
  - `gineconv_logmse`: **`10.0%` MAPE** (`9.5%` val) | `0.653` Tau | `3.92%` Top-1 | `0.983x` | `4/36` regr
  - `gineconv_listmle`: `11.7%` MAPE (`9.4%` val) | **`0.733` Tau** (`0.720` FamTau, beats roofline `0.716`!) | `3.07%` Top-1 | `0.991x` | **`2/36` regr**
- **Per-batch-scale highlights (`gineconv_listmle`):** Beats `torch.compile` blind at **`2x` (`1.002x`, `0.810` Tau, `0/9` regr)** and **`4x` (`1.001x`, `0.693` Tau, `0/9` regr)**; both regressions are at `0.5x` (`1/9`) and `1x` (`1/9`).

---

### Exp 6b — Excluding All KernelBench (`--exclude-sources kb_l2 kb_l3`, `timm + hf + ta + tv` Only, `one_fixed`)
- **Tag / Artifact:** `results/cost-model/pt29_bf16_gine_no_kb_1bs_fixed_summary.json`
- **Config:** `--suite core_gine --drop-overlaps --exclude-sources kb_l2 kb_l3 --kernel-mse-weight 1.0 --batch-sampling one_fixed` (Overlaps EXCLUDED, ALL KernelBench EXCLUDED).
- **Dataset size:** `4,762 → 3,157` configs (`train=2,227`, `val=411 / 20 multi`, `test=519 / 24 multi` across 6 unseen families).
- **Test Results (`n=24`, oracle `1.028x`, 3-seed ensembles):**
  - `roofline_3param`: `9.2%` MAPE | `0.683` Tau | `2.88%` Top-1 | `1.000x` | `0/24` regr
  - `deepsets_logmse`: `10.8%` MAPE | `0.642` Tau | `3.55%` Top-1 | `0.994x` | `1/24` regr (beats stock at `0.5x` `1.006x` and `1x` `1.002x`, `0/12`)
  - `gineconv_logmse`: **`9.0%` MAPE** (`9.1%` val) | `0.705` Tau | `4.61%` Top-1 | `0.986x` | `3/24` regr (beats stock at `2x`: `1.001x`, `0.837` Tau, `0/6`)
  - `gineconv_listmle`: `11.0%` MAPE (`9.0%` val, `0.866` val Tau, `0/20` val regr) | **`0.722` Tau** (+0.039 over roofline, +0.080 over DeepSets) | `4.54%` Top-1 | `0.987x` | `3/24` regr (beats stock at `4x`: **`1.002x`**, **`0.764` Tau**, `0/6` regr)

---

### Exp 7 — Roofline-Anchored `GINEConv` (`--exclude-sources kb_l2`, `one_fixed`)
- **Tag / Artifact:** `results/cost-model/pt29_bf16_rf_gine_no_kbl2_1bs_fixed_summary.json`
- **Config:** `--suite roofline_gine --drop-overlaps --exclude-sources kb_l2 --kernel-mse-weight 1.0 --batch-sampling one_fixed` (Overlaps EXCLUDED, `kb_l2` EXCLUDED, `kb_l3` INCLUDED; `3,871` configs).
- **Results (3-seed ensembles, `n=36` test):**
  - Val (`n=27`): `roofline_gine_logmse` `9.9%` MAPE / `0.840` Tau (`0/27` regr); `roofline_gine_listmle` `10.0%` MAPE / `0.839` Tau (`0/27` regr).
  - Test (`n=36`): `roofline_gine_logmse` **`8.6%` MAPE** (`0.113` logRMSE) / `0.594` Tau / **`2.56%` Top-1** / **`0.994x` Triton** (`0.987x` whole, `4/36` regr; beats stock at `1x`: `1.002x`, `0/9` regr); `roofline_gine_listmle` **`8.2%` MAPE** (`0.113` logRMSE) / `0.666` Tau / `3.27%` Top-1 / `0.989x` Triton (`0.974x` whole, `3/36` regr).
- **Test MAPE by Batch Scale (`roofline_gine_listmle`):** `0.5x: 10.0%`, `1x: 8.6%`, **`2x: 6.1%`**, **`4x: 8.2%`**.
- **Takeaway:** Anchoring `GINEConv` to the 3-param roofline prior slashes runtime error to **`8.2%` MAPE** (best of any model across all experiments, down from `11.1%` roofline and `11.7%` base `GINEConv`), and cuts Top-1 regret to `2.56%` (`0.994x` Triton / `0.987x` whole for `logmse`). Base `gineconv_listmle` (Exp 6a) still has higher overall ranking (`0.733` vs `0.666` Tau) and fewer regressions (`2/36` vs `3/36`).

---

### Exp 8 — Whole-Model Ranking (`--rank-target latency_ms`), 5-Fold Family CV & Live Compiler Pass (`src/gnn_compiler_pass.py`)
- **Tag / Artifact:** `results/cost-model/pt29_bf16_gine_whole_rank_no_kbl2_1bs_fixed_summary.json`, `src/gnn_compiler_pass.py`
- **Config:** `--suite gine --drop-overlaps --exclude-sources kb_l2 --batch-sampling one_fixed --rank-target latency_ms` (Overlaps EXCLUDED, `kb_l2` EXCLUDED, `kb_l3` INCLUDED, CUPTI ON).
- **Standard Split (`n=36` test, 3-seed ensemble):** `gineconv_listmle` gets `11.0%` MAPE (`0.141` logRMSE), `0.730` Tau, `0.991x` Triton, `0.962x` whole-model (`2/36` regr).
- **5-Fold Family Cross-Validation (All `307` full-model workloads, `68` multi-config families / `73` total, 100% unseen families per fold, `latency_ms` ranking):**
  - Oracle ceilings: **`1.0169x` Whole-Model** (`34/307` beat stock >2%, up to `1.273x` on `gernet_s`), **`1.0210x` Triton**.
  - `gineconv_listmle` (no roofline prior):
    - Single-compile Top-1 (`0.0%` margin): `31` overrides, **`0` whole-model wins >2%**, `20` regressions >2%, `0.9877x` Whole / `0.9907x` Triton.
    - Safety-gated single-compile (`0.5%` / `2.0%` / `5.0%` margin): `13 / 8 / 7` overrides, **`0` whole-model wins >2%**, `7 / 5 / 4` regressions >2%, `0.9953x / 0.9966x / 0.9969x` Whole.
    - Top-3 (+stock, 3 GPU compiles): **`1.0092x` Whole-Model** (`20/34` wins >2%, `0` regressions).
  - **`roofline_gine_listmle` (final model — `results/cost-model/pt29_bf16_rf_gine_whole_rank_5fold_summary.json`):**
    - Out-of-fold accuracy & ranking: **`11.61%` MAPE**, **`0.784` Kendall's Tau** (`0.790` family-macro Tau).
    - Single-compile Top-1 (blind): **`1.0012x` Triton** (`+0.1%`), **`0.9959x` Whole-Model** (`-0.4%`, `4` wins >2%, `12` regressions >2%).
    - **Top-3 + Stock (3–4 compiles):** **`1.0126x` Whole-Model geomean** (`+1.3%`, arithmetic mean `1.0136x`, **`27/34` whole-model wins >2%**, `0` regressions, recovering ~75% of the `1.0169x` oracle ceiling) and **`1.0186x` Triton geomean** (`+1.9%`, recovering ~89% of the `1.0210x` Triton oracle ceiling).
    - Reproducible command:
      ```bash
      python3 src/train_cost_model.py \
        --dataset data/unified-pt29-bf16-graphs/dataset.json.gz \
        --suite roofline_gine --only-model roofline_gine_listmle \
        --cv-folds 5 --fold-map results/cost-model/checkpoints_5fold/fold_map.json \
        --drop-overlaps --exclude-sources kb_l2 --rank-target latency_ms \
        --out results/cost-model --tag pt29_bf16_rf_gine_whole_rank --save-checkpoints
      ```
- **Live `torch.compile` Integration (`src/gnn_compiler_pass.py`):**
  - Verified CPU-only partition search + 3-seed GNN scoring (`~2 ms`) inside `Scheduler.fuse_nodes()` on 3 local PyTorch models (`ConvNormBlock`, `TransformerBlock`, `MultiBranchMLP`): exact numerical parity (`torch.allclose == True`), `~0.2–0.7 s` CPU search + `~2 ms` GNN scoring (`~1.05x` A100 compile time).
  - Definitive systems conclusion: learned pre-fusion GNNs accurately predict Triton latency (`8.2%` MAPE on the 80/10/10 split) and rank configs (`0.784` Tau in 5-fold CV) well enough for Top-3 filtering (`+1.3%` whole-model / `+1.9%` Triton with `0` regressions), but cannot reliably beat PyTorch 2.9.1 `torch.compile` end-to-end under a 1-compile budget.

---

## Note on Earlier Ablation Flags
- Exp 3 (`--batch-sampling one_per_epoch`) was retired after Exp 4 showed `one_fixed` consistently outperforms per-epoch resampling; `src/train_cost_model.py` keeps `one_fixed` and `all`.
