#!/usr/bin/env python3
"""Build the unified 4-batch-scale corpus combining all verified passing models:
  - 80 official expanded models (67 timm, 9 transformers, 3 torchaudio, 1 torchvision)
  - 39 passing KernelBench Level 3 full models (18 canonical families)
  - 100 passing KernelBench Level 2 operator models (99 families)

All batch-safe models are expanded across 0.5x, 1.0x, 2.0x, 4.0x and the requested precisions
(default: bf16, where VisionAttention fits at 4.0x on A100-40GB).
Pruned core canonical families are split 80/10/10; all 20 tracked overlap derivatives
are locked to their parent canonical family's exact split for leak-free ablation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def scale_tag(scale: float) -> str:
    if abs(scale - 1.0) < 1e-9:
        return "bs1"
    if float(scale).is_integer():
        return f"bs{int(scale)}"
    return f"bs{str(scale).replace('.', 'p')}"


def load_kb_passing_base_ids(kb_results_dir: Path) -> set[str]:
    passed = set()
    for tp in kb_results_dir.rglob("trials.jsonl"):
        if "preflight" in tp.parts:
            continue
        for line in tp.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") == "passed":
                passed.add(tp.parent.name)
                break
    return passed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expanded-corpus", type=Path, default=PROJECT_ROOT / "data/expanded-corpus")
    p.add_argument("--kb-corpus", type=Path, default=PROJECT_ROOT / "data/kernelbench-corpus")
    p.add_argument("--kb-results", type=Path, default=PROJECT_ROOT / "results/modal-kb-a100")
    p.add_argument("--corpus-out", type=Path, default=PROJECT_ROOT / "data/unified-corpus")
    p.add_argument("--splits-out", type=Path, default=PROJECT_ROOT / "data/unified-splits")
    p.add_argument("--batch-scales", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    p.add_argument("--precisions", type=str, nargs="+", default=["bf16"], choices=("fp32", "bf16", "fp16"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.corpus_out.exists():
        shutil.rmtree(args.corpus_out)
    if args.splits_out.exists():
        shutil.rmtree(args.splits_out)
    (args.corpus_out / "programs").mkdir(parents=True, exist_ok=True)
    args.splits_out.mkdir(parents=True, exist_ok=True)

    base_entries: list[dict] = []

    # 1. Load all 80 verified expanded models (1.0x base rows)
    exp_rows = [
        json.loads(line)
        for line in (args.expanded_corpus / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for r in exp_rows:
        if abs(float(r.get("batch_scale", 1.0)) - 1.0) > 1e-9:
            continue
        src_file = args.expanded_corpus / r["program_file"]
        rel_dst = Path("programs/expanded") / Path(r["program_file"]).relative_to("programs")
        dst_file = args.corpus_out / rel_dst
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        sha = hashlib.sha256(dst_file.read_bytes()).hexdigest()
        base_entries.append({
            "base_program_id": r["base_program_id"],
            "symbol_base": r["symbol"][:-4] if r["symbol"].endswith("_bs1") else r["symbol"],
            "loader": r.get("loader", "kernelbench"),
            "level": int(r["level"]),
            "family": r["family"],
            "source_group": r["source_group"],
            "is_overlap_variant": bool(r.get("is_overlap_variant", False)),
            "overlaps_with": r.get("overlaps_with", ""),
            "overlap_degree": r.get("overlap_degree", "unique"),
            "dim0_batch_safe": bool(r.get("dim0_batch_safe", True)),
            "program_file": str(rel_dst),
            "file_sha256": sha,
        })

    # 2. Load all passing KernelBench L2 & L3 base models (1.0x rows)
    kb_passed = load_kb_passing_base_ids(args.kb_results)
    kb_rows = [
        json.loads(line)
        for line in (args.kb_corpus / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for r in kb_rows:
        if abs(float(r.get("batch_scale", 1.0)) - 1.0) > 1e-9:
            continue
        if r["id"] not in kb_passed:
            continue
        src_file = args.kb_corpus / r["program_file"]
        rel_dst = Path("programs/kernelbench") / Path(r["program_file"]).relative_to("programs")
        dst_file = args.corpus_out / rel_dst
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        sha = hashlib.sha256(dst_file.read_bytes()).hexdigest()
        lvl = int(r["level"])
        base_entries.append({
            "base_program_id": r["base_program_id"],
            "symbol_base": r["symbol"][:-4] if r["symbol"].endswith("_bs1") else r["symbol"],
            "loader": r.get("loader", "kernelbench"),
            "level": lvl,
            "family": r["family"],
            "source_group": f"kb_l{lvl}",
            "is_overlap_variant": False,
            "overlaps_with": "",
            "overlap_degree": "unique",
            "dim0_batch_safe": bool(r.get("dim0_batch_safe", False)),
            "program_file": str(rel_dst),
            "file_sha256": sha,
        })

    # 3. Assign leak-free 80/10/10 splits on canonical families, stratified by source_group (core families)
    # All overlap derivatives inherit their parent canonical family's exact split.
    rng = random.Random(args.seed)
    fam_to_split: dict[str, str] = {}
    core_entries = [e for e in base_entries if not e["is_overlap_variant"]]

    for sg in ("kb_l2", "kb_l3", "timm", "transformers", "torchaudio", "torchvision"):
        fams = sorted({
            e["family"] for e in core_entries
            if e["source_group"] == sg and e["family"] not in fam_to_split
        })
        if not fams:
            continue
        rng.shuffle(fams)
        n = len(fams)
        n_val = max(1, round(n * 0.10)) if n >= 3 else 0
        n_test = max(1, round(n * 0.10)) if n >= 3 else 0
        n_train = n - n_val - n_test
        for fam in fams[:n_train]:
            fam_to_split[fam] = "train"
        for fam in fams[n_train : n_train + n_val]:
            fam_to_split[fam] = "validation"
        for fam in fams[n_train + n_val :]:
            fam_to_split[fam] = "test"

    for e in base_entries:
        if e["family"] not in fam_to_split:
            raise RuntimeError(f"Unassigned family: {e['family']} ({e['base_program_id']})")

    # 4. Expand batch scales x precisions.
    # - kb_l3_34_VanillaRNNHidden hardcodes hidden-state batch=8 -> only 1.0x is valid in any precision.
    # - kb_l3_31_VisionAttention hits 64.3 GB at 4.0x in fp32 (cap at [0.5, 1.0]),
    #   but fits on A100-40GB in bf16/fp16 (~32 GB), so full scales are restored for bf16/fp16.
    multi_prec = len(args.precisions) > 1
    manifest_rows: list[dict] = []
    by_split: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for e in base_entries:
        sp = fam_to_split[e["family"]]
        for prec in args.precisions:
            if e["base_program_id"] == "kb_l3_34_VanillaRNNHidden":
                scales = [s for s in args.batch_scales if abs(s - 1.0) < 1e-9]
            elif e["base_program_id"] == "kb_l3_31_VisionAttention" and prec == "fp32":
                scales = [s for s in args.batch_scales if s <= 1.0]
            else:
                scales = args.batch_scales if e["dim0_batch_safe"] else [1.0]

            for scale in scales:
                tag = scale_tag(scale)
                prec_suffix = f"__{prec}" if multi_prec else ""
                sym_prec = f"_{prec}" if multi_prec else ""
                row = {
                    "id": f"{e['base_program_id']}__{tag}{prec_suffix}",
                    "base_program_id": e["base_program_id"],
                    "loader": e["loader"],
                    "level": e["level"],
                    "family": e["family"],
                    "source_group": e["source_group"],
                    "is_overlap_variant": e["is_overlap_variant"],
                    "overlaps_with": e["overlaps_with"],
                    "overlap_degree": e["overlap_degree"],
                    "dim0_batch_safe": e["dim0_batch_safe"],
                    "precision": prec,
                    "symbol": f"{e['symbol_base']}_{tag}{sym_prec}",
                    "program_file": e["program_file"],
                    "file_sha256": e["file_sha256"],
                    "batch_scale": float(scale),
                }
                manifest_rows.append(row)
                by_split[sp].append(row)

    manifest_path = args.corpus_out / "manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(r) + "\n" for r in manifest_rows),
        encoding="utf-8",
    )
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    for sp, rows in by_split.items():
        (args.splits_out / f"{sp}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows),
            encoding="utf-8",
        )

    with (args.splits_out / "assignments.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "id", "split", "symbol", "family", "source_group", "precision",
                "is_overlap_variant", "overlaps_with", "overlap_degree",
                "level", "batch_scale", "dim0_batch_safe", "program_file",
            ],
        )
        w.writeheader()
        for sp, rows in by_split.items():
            for r in rows:
                w.writerow({
                    "id": r["id"],
                    "split": sp,
                    "symbol": r["symbol"],
                    "family": r["family"],
                    "source_group": r["source_group"],
                    "precision": r["precision"],
                    "is_overlap_variant": r["is_overlap_variant"],
                    "overlaps_with": r["overlaps_with"],
                    "overlap_degree": r["overlap_degree"],
                    "level": r["level"],
                    "batch_scale": r["batch_scale"],
                    "dim0_batch_safe": r["dim0_batch_safe"],
                    "program_file": r["program_file"],
                })

    full_model_fams = {e["family"] for e in base_entries if e["level"] == 3}
    l2_fams = {e["family"] for e in base_entries if e["level"] == 2}
    info = {
        "source_manifest_sha256": manifest_sha256,
        "base_models": len(base_entries),
        "by_source": {
            sg: sum(1 for e in base_entries if e["source_group"] == sg)
            for sg in ("timm", "transformers", "torchaudio", "torchvision", "kb_l3", "kb_l2")
        },
        "canonical_full_model_families": len(full_model_fams),
        "canonical_l2_families": len(l2_fams),
        "overlap_derivative_models": sum(1 for e in base_entries if e["is_overlap_variant"]),
        "batch_scales": args.batch_scales,
        "precisions": args.precisions,
        "total_workloads": len(manifest_rows),
        "full_model_families_by_split": {
            sp: sum(1 for fam in full_model_fams if fam_to_split[fam] == sp)
            for sp in ("train", "validation", "test")
        },
        "l2_families_by_split": {
            sp: sum(1 for fam in l2_fams if fam_to_split[fam] == sp)
            for sp in ("train", "validation", "test")
        },
        "workloads_by_split": {sp: len(rows) for sp, rows in by_split.items()},
    }
    (args.splits_out / "split_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
