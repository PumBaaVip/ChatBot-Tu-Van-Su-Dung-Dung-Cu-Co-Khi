"""Audit split manifests and stage a tool-only candidate for CNN preparation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageOps

from training.vision.audit_data import DATASETS, ROOT, SPLITS, STAGING, chart, load_json, read_rows, sha256, write_json, write_rows
from training.vision.protect_data_splits import protect


TIMESTAMP = re.compile(r"^((?:19|20)\d{6})[_-]?\d{6}(?:[_\-.]|$)")


def validate_mapping(mapping):
    labels = mapping["class_to_id"]
    assert len(labels) == mapping["num_classes"] and set(labels.values()) == set(range(len(labels))), "Invalid class IDs"
    assert mapping["id_to_class"] == {str(i): name for name, i in labels.items()}, "Inconsistent reverse mapping"
    assert set(mapping["class_metadata"]) == set(labels), "Missing class metadata"
    assert len({item["tool_id"] for item in mapping["class_metadata"].values()}) == len(labels), "Duplicate tool codes"
    for label, meta in mapping["class_metadata"].items():
        assert meta["class_id"] == labels[label], f"Wrong class ID for {label}"
        assert meta["tool_id"] and meta["name_vi"] and meta["name_en"], f"Incomplete class metadata for {label}"
    return labels


def validate_taxonomy(mappings, taxonomy):
    tool_ids = {item["tool_id"] for mapping in mappings.values() for item in mapping["class_metadata"].values()}
    parents = dict(taxonomy["parents"])
    for candidates in taxonomy["candidates"].values():
        for key, (vi, en, parent, *categories) in candidates.items():
            assert key not in tool_ids and vi and en and categories, f"Invalid candidate {key}"
            tool_ids.add(key)
            if parent:
                parents[key] = parent
    for start in parents:
        node, seen = start, set()
        while node in parents:
            assert node in tool_ids and node not in seen, f"Invalid parent chain for {start}"
            seen.add(node)
            node = parents[node]
        assert node in tool_ids, f"Unknown parent for {start}"


def local_image(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or unsafe image path: {relative}")
    return path


def validate_manifest(root, rows, mapping, decode=True):
    labels = validate_mapping(mapping)
    seen, paths = set(), set()
    assignments = defaultdict(set)
    conflicts = defaultdict(set)
    for row in rows:
        label, split = row["class_name"], row["split"]
        if split not in SPLITS or label not in labels or int(row["class_id"]) != labels[label]:
            raise ValueError(f"Invalid split or class: {row['sample_id']}")
        if row["sample_id"] in seen or row["processed_path"] in paths:
            raise ValueError(f"Duplicate sample ID or path: {row['sample_id']}")
        seen.add(row["sample_id"])
        paths.add(row["processed_path"])
        if row["tool_id"] != mapping["class_metadata"][label]["tool_id"]:
            raise ValueError(f"Invalid tool code: {row['sample_id']}")
        for key in ("source_group", "similarity_group", "pixel_sha256", "sha256"):
            if not row.get(key):
                raise ValueError(f"Missing {key}: {row['sample_id']}")
            assignments[key, row[key]].add(split)
        conflicts[row["pixel_sha256"]].add(label)
    leaks = [(key, value) for (key, value), splits in assignments.items() if len(splits) > 1]
    label_conflicts = [digest for digest, values in conflicts.items() if len(values) > 1]

    def check(row):
        path = local_image(root, row["processed_path"])
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Image checksum differs: {path}")
        if decode:
            with Image.open(path) as encoded:
                image = ImageOps.exif_transpose(encoded).convert("RGB")
                if min(image.size) < 32:
                    raise ValueError(f"Image too small: {path}")
                digest = hashlib.sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()
                if digest != row["pixel_sha256"]:
                    raise ValueError(f"Decoded-pixel checksum differs: {path}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(check, rows):
            pass
    return leaks, label_conflicts


def pair_scores(root, pairs, lookup):
    @lru_cache(maxsize=1024)
    def thumbnail(sample_id):
        with Image.open(local_image(root, lookup[sample_id]["processed_path"])) as source:
            image = ImageOps.exif_transpose(source).convert("RGB").resize((72, 72), Image.Resampling.LANCZOS)
            return np.asarray(image, dtype=np.float32) / 255

    for row in pairs:
        a, b = (thumbnail(row[key]) for key in ("left_id", "right_id"))
        gray_a, gray_b = a.mean(axis=2), b.mean(axis=2)
        centered_a, centered_b = gray_a - gray_a.mean(), gray_b - gray_b.mean()
        denominator = np.linalg.norm(centered_a) * np.linalg.norm(centered_b)
        correlation = float(np.sum(centered_a * centered_b) / denominator) if denominator else 0.0
        mae = float(np.abs(a - b).mean())
        yield {
            **row, "gray_correlation": round(correlation, 6), "rgb_mae": round(mae, 6),
            "review_priority": "high" if correlation >= .95 and mae <= .07 else "manual_review",
            "action": "grouped_within_dataset" if row["scope"] != "cross_dataset" else "flagged_cross_dataset",
        }


def tool_only_mapping(mapping, excluded_labels):
    labels = {label: i for i, label in enumerate(
        label for label in sorted(mapping["class_to_id"], key=mapping["class_to_id"].get)
        if label not in excluded_labels
    )}
    return {
        "dataset_name": mapping["dataset_name"], "num_classes": len(labels), "class_to_id": labels,
        "id_to_class": {str(i): label for label, i in labels.items()},
        "vietnamese_names": {label: mapping["vietnamese_names"][label] for label in labels},
        "class_metadata": {label: {**mapping["class_metadata"][label], "class_id": i} for label, i in labels.items()},
    }


def coverage(rows, labels):
    counts = Counter((r["class_name"], r["split"]) for r in rows)
    groups = defaultdict(set)
    for row in rows:
        groups[row["class_name"], row["split"]].add(row["similarity_group"])
    return [
        {"class_name": label, **{f"{s}_images": counts[label, s] for s in SPLITS},
         **{f"{s}_groups": len(groups[label, s]) for s in SPLITS}}
        for label in labels
    ]


def stage(root, review, output, decode):
    output.mkdir(parents=True, exist_ok=True)
    original = {ds: read_rows(review / ds / "normalized_manifest.csv") for ds in DATASETS}
    mappings = {ds: load_json(review / ds / "class_mapping.json") for ds in DATASETS}
    validate_taxonomy(mappings, load_json(Path(__file__).with_name("data_taxonomy.json")))
    pairs = read_rows(review / "near_duplicate_review.csv")
    lookup = {r["sample_id"]: r for rows in original.values() for r in rows}
    scored = list(pair_scores(root, pairs, lookup))
    write_rows(output / "pair_assessment.csv", tuple(scored[0]), scored)
    findings = read_rows(review / "visual_findings.csv")
    quality = {r["sample_id"]: r["finding"] for r in findings}
    summary = {
        "pair_assessment": dict(Counter((r["review_priority"] for r in scored))),
        "cross_dataset_pairs_pending": sum(r["scope"] == "cross_dataset" for r in scored),
        "datasets": {},
    }
    for ds in DATASETS:
        folder = output / ds
        folder.mkdir(exist_ok=True)
        rows = original[ds]
        scope_exclusion = {"Gun"} if ds == "dataset_3" else set()
        mapping = tool_only_mapping(mappings[ds], scope_exclusion)
        historical_sources = Counter()
        capture_groups = Counter()
        for row in rows:
            if row["class_name"] in scope_exclusion:
                historical_sources[row["split"]] += 1
            if ds == "dataset_3" and (date := TIMESTAMP.match(row["source_image"])):
                row["original_source_group"] = row["source_group"]
                row["source_group"] = f"capture-date:{date[1]}"
                capture_groups[row["split"]] += 1
            else:
                row["original_source_group"] = row["source_group"]
        kept, held, groups = protect(rows, [
            p for p in pairs if p["left_dataset"] == p["right_dataset"] == ds
        ])
        labels_by_pixels = defaultdict(set)
        for row in rows:
            labels_by_pixels[row["pixel_sha256"]].add(row["class_name"])
        final, excluded = [], []
        duplicates = set()
        for row in kept + held:
            label = row["class_name"]
            if label in scope_exclusion:
                reason = "historical_label_outside_mechanical_scope"
            elif row["sample_id"] in quality:
                reason = "visual_finding: " + quality[row["sample_id"]]
            elif len(labels_by_pixels[row["pixel_sha256"]]) > 1:
                reason = "exact_pixel_label_conflict_pending_review"
            elif row["split"] != row["protected_split"]:
                reason = "source_or_similarity_group_protected_in_" + row["protected_split"]
            elif row["pixel_sha256"] in duplicates:
                reason = "exact_duplicate_in_working_split"
            else:
                duplicates.add(row["pixel_sha256"])
                final.append({**row, "class_id": mapping["class_to_id"][label]})
                continue
            excluded.append({**row, "exclusion_reason": reason})
        leaks, conflicts = validate_manifest(root, final, mapping, decode)
        counts = coverage(final, mapping["class_to_id"])
        missing = {s: [r["class_name"] for r in counts if r[f"{s}_groups"] == 0] for s in SPLITS}
        sparse = {s: [r["class_name"] for r in counts if 0 < r[f"{s}_groups"] < 3] for s in SPLITS}
        write_json(folder / "class_mapping.json", mapping)
        write_rows(folder / "working_manifest.csv", tuple(final[0]), final)
        write_rows(folder / "exclusion_log.csv", tuple(excluded[0]), excluded)
        write_rows(folder / "coverage.csv", tuple(counts[0]), counts)
        chart(final, folder)
        summary["datasets"][ds] = {
            "baseline_labels": mappings[ds]["num_classes"], "baseline_images": len(rows),
            "working_labels": mapping["num_classes"], "working_splits": dict(Counter(r["split"] for r in final)),
            "excluded_rows": len(excluded), "historical_scope_exclusion": dict(historical_sources),
            "date_group_input_splits": dict(capture_groups), **groups,
            "leaks": leaks, "pixel_label_conflicts": conflicts, "missing_classes": missing,
            "classes_with_one_or_two_groups": sparse, "external_independent_test_images": 0,
        }
        print(ds, summary["datasets"][ds], flush=True)
    write_json(output / "preflight.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-decode", action="store_true")
    args = parser.parse_args()
    stage(ROOT, STAGING / "review", STAGING / "recovery", not args.skip_decode)


if __name__ == "__main__":
    main()
