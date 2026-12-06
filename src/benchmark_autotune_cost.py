#!/usr/bin/env python3
"""Benchmark real A100 compile/autotune time vs. live CPU GNN scoring time for Top-K autotuning.

Uses:
  - Real A100 `compile_and_first_execution_seconds` and `trial_wall_seconds` from collected trials.jsonl.
  - Live measured CPU inference time of the saved 3-seed GINEConv / Roofline-GINE checkpoints.
  - Evaluates on unseen test workloads (`--drop-overlaps --exclude-sources kb_l2`, pool size > 10 configs).
"""
from __future__ import annotations

from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from train_cost_model import AdditiveKernelNet, prepare_split_tensors

RESULTS_DIR = PROJECT_ROOT / "results/lambda-unified-pt29-bf16-a100"
DS_PATH = PROJECT_ROOT / "data/unified-pt29-bf16-graphs/dataset.json.gz"
CKPT_DIR = PROJECT_ROOT / "results/cost-model/checkpoints"
PRED_GINE = PROJECT_ROOT / "results/cost-model/pt29_bf16_gine_no_kbl2_1bs_fixed_predictions.json"
PRED_RF_GINE = PROJECT_ROOT / "results/cost-model/pt29_bf16_rf_gine_no_kbl2_1bs_fixed_predictions.json"


def load_trial_timings(pids: set[str]) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    for p in sorted(RESULTS_DIR.rglob("trials.jsonl")):
        if "preflight" in p.parts:
            continue
        pid = p.parent.name
        if pid not in pids:
            continue
        for line in p.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = r.get("configuration_id")
            if cid:
                out[(pid, cid)] = {
                    "compile_s": float(r.get("compile_and_first_execution_seconds", 0.0)),
                    "wall_s": float(r.get("trial_wall_seconds", 0.0)),
                }
    return out


def time_cpu_ensemble_ms(model_prefix: str, cfgs: list[dict], kernels: dict, seeds=(42, 43, 44)) -> float:
    """Measure real wall-clock CPU inference time (ms) for 3-seed ensemble scoring `cfgs`."""
    models = []
    norm = None
    for s in seeds:
        ckpt = torch.load(CKPT_DIR / f"{model_prefix}_seed{s}.pt", map_location="cpu", weights_only=False)
        m = AdditiveKernelNet(
            in_dim=int(ckpt["in_dim"]),
            edge_dim=int(ckpt["edge_dim"]),
            hidden_dim=int(ckpt["hidden_dim"]),
            num_layers=int(ckpt["num_layers"]),
            arch=str(ckpt["arch"]),
        )
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        models.append(m)
        if norm is None:
            norm = (ckpt["x_mean"], ckpt["x_std"], ckpt["e_mean"], ckpt["e_std"])

    x_mean, x_std, e_mean, e_std = norm
    packed = prepare_split_tensors(cfgs, kernels, x_mean, x_std, e_mean, e_std)
    # Warmup once, then average 5 runs
    with torch.no_grad():
        for m in models:
            _ = m(packed)
    t0 = time.perf_counter()
    n_rep = 5
    with torch.no_grad():
        for _ in range(n_rep):
            for m in models:
                _ = m(packed)
    return (time.perf_counter() - t0) * 1000.0 / n_rep


def main() -> None:
    ds = json.load(gzip.open(DS_PATH, "rt"))
    kernels = ds["kernels"]
    test_cfgs = [
        c for c in ds["configs"]
        if c["split"] == "test"
        and not c.get("is_overlap_variant", False)
        and c.get("source_group") != "kb_l2"
    ]
    by_prog = defaultdict(list)
    for i, c in enumerate(test_cfgs):
        by_prog[c["program_id"]].append((i, c))

    big = [(pid, items) for pid, items in sorted(by_prog.items()) if len(items) > 10]
    timings = load_trial_timings({pid for pid, _ in big})

    preds_gine = json.loads(PRED_GINE.read_text())["gineconv_listmle"]["test_ens"]
    preds_rf_gine = json.loads(PRED_RF_GINE.read_text())["roofline_gine_listmle"]["test_ens"]
    preds_rf = json.loads(PRED_GINE.read_text())["roofline_3param"]["test"]

    # Measure live CPU inference time per workload
    cpu_ms_gine = [time_cpu_ensemble_ms("gineconv_listmle", [c for _, c in items], kernels) for _, items in big]
    cpu_ms_rf_gine = [time_cpu_ensemble_ms("roofline_gine_listmle", [c for _, c in items], kernels) for _, items in big]

    print(f"Benchmarking {len(big)} unseen full-model test workloads with >10 configs (pool sizes: {[len(v) for _, v in big]})")
    print(f"Live 3-seed CPU scoring time per workload: GINEConv={np.mean(cpu_ms_gine):.1f} ms (max {np.max(cpu_ms_gine):.1f} ms) | Roofline-GINE={np.mean(cpu_ms_rf_gine):.1f} ms (max {np.max(cpu_ms_rf_gine):.1f} ms)\n")

    def eval_mode(label: str, pred_arr: list[float] | None, k: int | None, include_stock: bool, cpu_ms_list: list[float]):
        compile_secs, wall_secs, tr_sps, wh_sps = [], [], [], []
        for idx_p, (pid, items) in enumerate(big):
            idxs = [i for i, _ in items]
            cfgs = [c for _, c in items]
            base_local = next(j for j, c in enumerate(cfgs) if c.get("policy") == "baseline")
            base_cfg = cfgs[base_local]

            if pred_arr is None and k == 1:
                chosen_locals = [base_local]
            elif pred_arr is None and k is None:
                chosen_locals = list(range(len(cfgs)))
            else:
                order = list(np.argsort([pred_arr[i] for i in idxs]))
                chosen_locals = order[:k]
                if include_stock and base_local not in chosen_locals:
                    chosen_locals = chosen_locals[: max(0, k - 1)] + [base_local]

            c_sec = sum(timings[(pid, cfgs[j]["configuration_id"])]["compile_s"] for j in chosen_locals) + cpu_ms_list[idx_p] / 1000.0
            w_sec = sum(timings[(pid, cfgs[j]["configuration_id"])]["wall_s"] for j in chosen_locals) + cpu_ms_list[idx_p] / 1000.0
            compile_secs.append(c_sec)
            wall_secs.append(w_sec)

            # Among the K configs compiled & timed on GPU, pick the fastest measured Triton / whole-model
            best_tr = min((cfgs[j] for j in chosen_locals), key=lambda c: c["triton_total_ms"])
            best_wh = min((cfgs[j] for j in chosen_locals), key=lambda c: c["latency_ms"])
            tr_sps.append(base_cfg["triton_total_ms"] / best_tr["triton_total_ms"])
            wh_sps.append(base_cfg["latency_ms"] / best_wh["latency_ms"])

        geo = lambda v: float(np.exp(np.mean(np.log(v))))
        return {
            "label": label,
            "mean_compile_s": float(np.mean(compile_secs)),
            "mean_wall_s": float(np.mean(wall_secs)),
            "total_wall_s": float(np.sum(wall_secs)),
            "cpu_ms": float(np.mean(cpu_ms_list)),
            "tr_sp": geo(tr_sps),
            "wh_sp": geo(wh_sps),
        }

    zeros = [0.0] * len(big)
    rows = [
        eval_mode("Stock torch.compile (1 cfg)", None, 1, True, zeros),
        eval_mode("GINEConv Top-1 (blind)", preds_gine, 1, False, cpu_ms_gine),
        eval_mode("GINEConv Top-3 (+stock)", preds_gine, 3, True, cpu_ms_gine),
        eval_mode("GINEConv Top-5 (+stock)", preds_gine, 5, True, cpu_ms_gine),
        eval_mode("Roofline-GINE Top-3 (+stock)", preds_rf_gine, 3, True, cpu_ms_rf_gine),
        eval_mode("Roofline-GINE Top-5 (+stock)", preds_rf_gine, 5, True, cpu_ms_rf_gine),
        eval_mode("Roofline 3-param Top-5 (+stock)", preds_rf, 5, True, zeros),
        eval_mode("Brute-Force GPU (all N cfgs)", None, None, True, zeros),
    ]
    bf_wall = rows[-1]["mean_wall_s"]
    print(f"{'Mode':<32} | {'CPU GNN':>8} | {'Avg Wall/Model':>14} | {'vs BruteForce':>13} | {'Triton Spd':>10} | {'Whole Spd':>9}")
    print("-" * 102)
    for r in rows:
        sp_bf = bf_wall / max(r["mean_wall_s"], 1e-6)
        print(
            f"{r['label']:<32} | {r['cpu_ms']:6.1f}ms | {r['mean_wall_s']:12.1f}s | {sp_bf:11.1f}x | {r['tr_sp']:9.3f}x | {r['wh_sp']:8.3f}x"
        )


if __name__ == "__main__":
    main()
