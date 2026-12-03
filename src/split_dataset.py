"""Save a reproducible 80/10/10 random split of individual passing programs.

The default seed is 42. No grouping or stratification is performed. Source code,
input recipes and existing compilation results are preserved. Split manifests
retain the original program_file paths, relative to the source corpus directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def split_rows(rows, seed=42):
    ids = [row["id"] for row in rows]
    if not ids or any(not isinstance(x, str) or not x for x in ids):
        raise ValueError("Expected nonempty program IDs")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate program IDs in the source manifest")
    shuffled = sorted(rows, key=lambda row: row["id"])
    random.Random(seed).shuffle(shuffled)
    n_train, n_validation = len(rows) * 8 // 10, len(rows) // 10
    splits = {
        "train": shuffled[:n_train],
        "validation": shuffled[n_train:n_train+n_validation],
        "test": shuffled[n_train+n_validation:],
    }
    assigned = [r["id"] for subset in splits.values() for r in subset]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(ids):
        raise RuntimeError("Split assignments are not complete and disjoint")
    return splits


def save_splits(corpus, output, seed=42):
    corpus, output = Path(corpus).expanduser().resolve(), Path(output).expanduser().resolve()
    manifest = corpus / "manifest.jsonl"
    if output.exists():
        raise FileExistsError(f"Split directory already exists; choose a fresh --output: {output}")
    if output == corpus or output.is_relative_to(corpus) or corpus.is_relative_to(output):
        raise ValueError("Source corpus and split directory must be separate without nesting")
    source_bytes = manifest.read_bytes()
    rows = [json.loads(line) for line in source_bytes.decode("utf-8").splitlines() if line.strip()]
    splits = split_rows(rows, seed)
    metadata = {
        "seed": seed,
        "method": "Sort by program ID, then shuffle with Python random.Random(seed)",
        "assignment_unit": "individual program ID",
        "grouping": False,
        "stratification": False,
        "requested_ratios": {"train": 0.8, "validation": 0.1, "test": 0.1},
        "rounding": "Floor train and validation counts; assign the remainder to test",
        "source_corpus_name": corpus.name,
        "source_manifest_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "program_file_paths_relative_to": "the source corpus directory, not the split directory",
        "total_programs": len(rows),
        "counts": {name: len(subset) for name, subset in splits.items()},
        "actual_percentages": {name: 100*len(subset)/len(rows) for name, subset in splits.items()},
        "derived_samples": "All input variants, fusion configurations and kernels inherit their source program ID's split",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="program-splits-", dir=output.parent) as temporary:
        staging = Path(temporary) / "splits"
        staging.mkdir()
        assignments = []
        for name, subset in splits.items():
            path = staging / (name + ".jsonl")
            path.write_text("".join(json.dumps(row) + "\n" for row in subset), encoding="utf-8")
            assignments.extend({"id": r["id"], "split": name, "symbol": r.get("symbol", ""),
                                "program_file": r["program_file"]} for r in subset)
        with (staging / "assignments.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", "split", "symbol", "program_file"])
            writer.writeheader()
            writer.writerows(sorted(assignments, key=lambda row: row["id"]))
        (staging / "split_info.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        (staging / "README.md").write_text(
            "# Random program splits\n\n"
            "train.jsonl, validation.jsonl and test.jsonl contain complete original manifest records. "
            "The source implementations remain in data/paritybench-passed/programs; program_file paths "
            "in these manifests are relative to data/paritybench-passed. Code and inputs are not duplicated or rewritten.\n\n"
            "assignments.csv maps each program ID to exactly one split. All future input variants, "
            "fusion configurations and kernels must inherit their originating program ID's assignment.\n\n"
            "split_info.json records the seed, counts, source manifest checksum and rounding rule. "
            "This is a random split of individual programs, without source-project or architecture-family holdouts. "
            "Related implementations across different program IDs can appear in different splits.\n\n"
            "Reproduce from the project root with:\n\n"
            "```sh\npython3 src/split_dataset.py --seed 42 --output data/reproduced-splits\n```\n",
            encoding="utf-8")
        staging.rename(output)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=PROJECT_ROOT / "data/paritybench-passed")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/paritybench-splits")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        metadata = save_splits(args.corpus, args.output, args.seed)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Split failed: {exc}\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
