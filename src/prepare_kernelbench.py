#!/usr/bin/env python3
"""Prepare KernelBench Level 2 & Level 3 corpus with leak-free family splits and safe batch scaling."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Coarse architecture family keywords so related Level 3 variants never cross train/val/test.
FAMILY_PATTERNS = [
    ("resnet", r"resnet"),
    ("densenet", r"densenet"),
    ("efficientnet", r"efficientnet"),
    ("mobilenet", r"mobilenet"),
    ("shufflenet", r"shufflenet"),
    ("squeezenet", r"squeezenet"),
    ("vgg", r"vgg"),
    ("alexnet", r"alexnet"),
    ("googlenet", r"googlenet|inception"),
    ("regnet", r"regnet"),
    ("swin", r"swin"),
    ("vit", r"visiontransformer|vit|visionattention"),
    ("minigpt", r"minigpt|mingpt|gpt|reluselfattention"),
    ("unet", r"unet"),
    ("mamba", r"mamba"),
    ("lstm", r"lstm"),
    ("gru", r"gru"),
    ("vanillarnn", r"vanillarnn"),
    ("netvlad", r"netvlad"),
    ("mlp", r"mlp"),
]


def infer_family(level: int, stem: str) -> str:
    lower = stem.lower()
    if level == 3:
        for family, pattern in FAMILY_PATTERNS:
            if re.search(pattern, lower):
                return f"l3_{family}"
    cleaned = re.sub(r"^\d+_", "", lower)
    return f"l{level}_{cleaned}"


def is_dim0_batch_safe(src_text: str) -> bool:
    """Return True only when dim-0 batch scaling is safe (no batch_in_init, seq-first, or hardcoded view)."""
    if re.search(r"def __init__[^:]*batch", src_text):
        return False
    if re.search(r"torch\.randn?\(\s*\(?\s*(seq_len|num_layers|self\.num_layers)", src_text):
        return False
    if re.search(r"batch_first\s*=\s*False", src_text):
        return False
    if re.search(r"\.(view|reshape)\(\s*(batch_size|self\.batch_size|\d+)", src_text):
        return False
    return True


def scale_tag(scale: float) -> str:
    text = f"{scale:g}".replace(".", "p")
    return f"bs{text}"


def discover_programs(source_root: Path, levels: list[int]) -> list[dict]:
    kb_dir = source_root / "KernelBench"
    if not kb_dir.exists():
        kb_dir = source_root
    items = []
    for level in levels:
        level_dir = kb_dir / f"level{level}"
        if not level_dir.exists():
            raise FileNotFoundError(f"Expected KernelBench directory not found: {level_dir}")
        for py_file in sorted(level_dir.glob("*.py")):
            if py_file.name.startswith("__"):
                continue
            stem = py_file.stem
            txt = py_file.read_text(encoding="utf-8", errors="ignore")
            items.append({
                "level": level,
                "stem": stem,
                "symbol": re.sub(r"^\d+_", "", stem),
                "family": infer_family(level, stem),
                "dim0_batch_safe": is_dim0_batch_safe(txt),
                "src_path": py_file,
            })
    if not items:
        raise ValueError(f"No .py tasks found under {kb_dir} for levels {levels}")
    return items


def assign_family_splits(items: list[dict], seed: int) -> dict[str, str]:
    """Assign families to train/validation/test (~70/15/15) stratified by level."""
    rng = random.Random(seed)
    family_split: dict[str, str] = {}
    for level in sorted({x["level"] for x in items}):
        families = sorted({x["family"] for x in items if x["level"] == level})
        rng.shuffle(families)
        n = len(families)
        n_val = max(1, round(n * 0.15)) if n >= 6 else (1 if n >= 3 else 0)
        n_test = max(1, round(n * 0.15)) if n >= 6 else (1 if n >= 3 else 0)
        n_train = n - n_val - n_test
        for fam in families[:n_train]:
            family_split[fam] = "train"
        for fam in families[n_train : n_train + n_val]:
            family_split[fam] = "validation"
        for fam in families[n_train + n_val :]:
            family_split[fam] = "test"
    return family_split


def write_corpus_and_splits(
    rows: list[dict],
    split_map: dict[str, str],
    corpus_out: Path,
    splits_out: Path,
    meta_extra: dict,
) -> None:
    corpus_out.mkdir(parents=True, exist_ok=True)
    manifest_path = corpus_out / "manifest.jsonl"
    manifest_text = "".join(json.dumps(r) + "\n" for r in rows)
    manifest_path.write_text(manifest_text, encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    splits_out.mkdir(parents=True, exist_ok=True)
    grouped = {"train": [], "validation": [], "test": []}
    assignments = []
    for r in rows:
        sp = split_map[r["id"]]
        grouped[sp].append(r)
        assignments.append({
            "id": r["id"],
            "split": sp,
            "symbol": r["symbol"],
            "family": r["family"],
            "level": r["level"],
            "batch_scale": r["batch_scale"],
            "dim0_batch_safe": r.get("dim0_batch_safe", True),
            "program_file": r["program_file"],
        })

    for name, subset in grouped.items():
        (splits_out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in subset), encoding="utf-8"
        )
    with (splits_out / "assignments.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["id", "split", "symbol", "family", "level", "batch_scale", "dim0_batch_safe", "program_file"],
        )
        writer.writeheader()
        writer.writerows(sorted(assignments, key=lambda x: x["id"]))

    split_info = {
        "source_manifest_sha256": manifest_sha,
        "total_programs": len(rows),
        "counts": {k: len(v) for k, v in grouped.items()},
        "grouping": "architecture_family",
        "stratification": "kernelbench_level",
        **meta_extra,
    }
    (splits_out / "split_info.json").write_text(json.dumps(split_info, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=PROJECT_ROOT / "data/raw/kernelbench")
    p.add_argument("--corpus-out", type=Path, default=PROJECT_ROOT / "data/kernelbench-corpus")
    p.add_argument("--splits-out", type=Path, default=PROJECT_ROOT / "data/kernelbench-splits")
    p.add_argument("--pilot-corpus-out", type=Path, default=PROJECT_ROOT / "data/kernelbench-pilot")
    p.add_argument("--pilot-splits-out", type=Path, default=PROJECT_ROOT / "data/kernelbench-pilot-splits")
    p.add_argument("--levels", type=str, default="2,3", help="Comma-separated KernelBench levels (e.g. 2,3)")
    p.add_argument("--level2-scales", type=str, default="1.0", help="Comma-separated batch scales for Level 2")
    p.add_argument("--level3-scales", type=str, default="0.5,1.0,2.0", help="Comma-separated batch scales for safe Level 3 models")
    p.add_argument("--pilot-count", type=int, default=5, help="Number of train-only Level 3 models for a small test set")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    l2_scales = [float(x.strip()) for x in args.level2_scales.split(",") if x.strip()]
    l3_scales = [float(x.strip()) for x in args.level3_scales.split(",") if x.strip()]

    base_items = discover_programs(args.source, levels)
    family_split = assign_family_splits(base_items, args.seed)

    if args.corpus_out.exists():
        shutil.rmtree(args.corpus_out)
    if args.splits_out.exists():
        shutil.rmtree(args.splits_out)

    programs_dir = args.corpus_out / "programs"
    programs_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    split_map: dict[str, str] = {}
    safe_l3_count = 0
    for item in base_items:
        rel_path = Path("programs") / f"level{item['level']}" / item["src_path"].name
        dst_path = args.corpus_out / rel_path
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item["src_path"], dst_path)
        sha = hashlib.sha256(dst_path.read_bytes()).hexdigest()

        if item["level"] == 3:
            scales = l3_scales if item["dim0_batch_safe"] else [1.0]
            if item["dim0_batch_safe"]:
                safe_l3_count += 1
        else:
            scales = l2_scales

        for scale in scales:
            pid = f"kb_l{item['level']}_{item['stem']}__{scale_tag(scale)}"
            row = {
                "id": pid,
                "base_program_id": f"kb_l{item['level']}_{item['stem']}",
                "loader": "kernelbench",
                "level": item["level"],
                "family": item["family"],
                "dim0_batch_safe": item["dim0_batch_safe"],
                "symbol": f"{item['symbol']}_{scale_tag(scale)}",
                "program_file": str(rel_path),
                "file_sha256": sha,
                "batch_scale": scale,
            }
            rows.append(row)
            split_map[pid] = family_split[item["family"]]

    write_corpus_and_splits(
        rows,
        split_map,
        args.corpus_out,
        args.splits_out,
        meta_extra={
            "seed": args.seed,
            "levels": levels,
            "level2_scales": l2_scales,
            "level3_scales": l3_scales,
            "level3_batch_safe_base_count": safe_l3_count,
            "base_program_count": len(base_items),
            "family_count": len(family_split),
        },
    )

    # Build a small train-only subset so quick tests never touch validation or test families.
    preferred = ["RegNet", "MobileNetV1", "VisionTransformer", "ResNet18", "SwinMLP", "EfficientNetMBConv"]
    l3_train = [r for r in rows if r["level"] == 3 and r["batch_scale"] == 1.0 and split_map[r["id"]] == "train"]
    pilot_rows = []
    seen_fams = set()
    for name in preferred:
        for r in l3_train:
            if r["symbol"].startswith(name + "_") and r["family"] not in seen_fams:
                pilot_rows.append(r)
                seen_fams.add(r["family"])
                break
        if len(pilot_rows) >= args.pilot_count:
            break
    for r in l3_train:
        if len(pilot_rows) >= args.pilot_count:
            break
        if r["family"] not in seen_fams:
            pilot_rows.append(r)
            seen_fams.add(r["family"])

    if pilot_rows:
        if args.pilot_corpus_out.exists():
            shutil.rmtree(args.pilot_corpus_out)
        if args.pilot_splits_out.exists():
            shutil.rmtree(args.pilot_splits_out)
        pilot_programs_dir = args.pilot_corpus_out / "programs"
        pilot_programs_dir.mkdir(parents=True, exist_ok=True)
        for r in pilot_rows:
            src = args.corpus_out / r["program_file"]
            dst = args.pilot_corpus_out / r["program_file"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        pilot_split_map = {r["id"]: split_map[r["id"]] for r in pilot_rows}
        write_corpus_and_splits(
            pilot_rows,
            pilot_split_map,
            args.pilot_corpus_out,
            args.pilot_splits_out,
            meta_extra={"seed": args.seed, "pilot": True, "pilot_count": len(pilot_rows)},
        )

    print(
        json.dumps(
            {
                "base_programs": len(base_items),
                "families": len(family_split),
                "level3_batch_safe_base_count": safe_l3_count,
                "expanded_workloads": len(rows),
                "split_counts": {
                    sp: sum(1 for v in split_map.values() if v == sp)
                    for sp in ("train", "validation", "test")
                },
                "pilot_workloads": [r["symbol"] for r in pilot_rows],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
