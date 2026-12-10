"""Conservatively isolate possible leakage while preserving the original test rows."""
from __future__ import annotations

from collections import Counter, defaultdict
import re

from training.vision.audit_data import DATASETS, SPLITS, STAGING, chart, read_rows, write_json, write_rows


ROBOFLOW_SUFFIX = re.compile(r"\.rf\.[0-9a-f]{32}\.(?:jpg|jpeg|png)$", re.IGNORECASE)


def underlying_source(row):
    source = row["source_group"]
    return ROBOFLOW_SUFFIX.sub("", source) if row["origin"] == "baseline" else source


def protect(rows, pairs, visual_exclusions=()):
    """Treat source names and perceptual matches as evidence for a conservative split."""
    leaders = {row["sample_id"]: row["sample_id"] for row in rows}

    def find(node):
        while leaders[node] != node:
            leaders[node] = leaders[leaders[node]]
            node = leaders[node]
        return node

    def join(left, right):
        left, right = sorted((find(left), find(right)))
        leaders[right] = left

    by_source = defaultdict(list)
    by_pixels = defaultdict(list)
    for row in rows:
        by_source[underlying_source(row)].append(row)
        if row.get("pixel_sha256"):
            by_pixels[row["pixel_sha256"]].append(row)
    for group in (*by_source.values(), *by_pixels.values()):
        for row in group[1:]:
            join(group[0]["sample_id"], row["sample_id"])
    for pair in pairs:
        join(pair["left_id"], pair["right_id"])

    components = defaultdict(list)
    for row in rows:
        components[find(row["sample_id"])].append(row)
    confident_visual_exclusions = {row["sample_id"]: row["finding"] for row in visual_exclusions}
    accepted, excluded = [], []
    for component, rows_in_component in components.items():
        protected_split = max((row["split"] for row in rows_in_component), key=SPLITS.index)
        for row in rows_in_component:
            sample_id = row["sample_id"]
            annotated = {
                **row, "underlying_source": underlying_source(row),
                "similarity_group": component, "protected_split": protected_split,
                "review_finding": confident_visual_exclusions.get(sample_id, ""),
            }
            if row["split"] != protected_split or (
                row["split"] != "test" and sample_id in confident_visual_exclusions
            ):
                excluded.append(annotated)
            else:
                accepted.append(annotated)
    originals = defaultdict(set)
    for row in rows:
        originals[underlying_source(row)].add(row["split"])
    return accepted, excluded, {
        "source_keys": len(originals),
        "source_keys_across_splits": sum(len(splits) > 1 for splits in originals.values()),
        "similarity_groups_across_splits": sum(
            len({row["split"] for row in group}) > 1 for group in components.values()
        ),
    }


def main():
    preview = STAGING / "review"
    near = read_rows(preview / "near_duplicate_review.csv")
    findings_path = preview / "visual_findings.csv"
    findings = read_rows(findings_path) if findings_path.exists() else []
    summary = {}
    for dataset in DATASETS:
        folder = preview / dataset
        rows = read_rows(folder / "normalized_manifest.csv")
        held_out = {row["sample_id"] for row in rows if row["split"] == "test"}
        near_same_dataset = [pair for pair in near if pair["left_dataset"] == pair["right_dataset"] == dataset]
        available_ids = {row["sample_id"] for row in rows}
        visual = [finding for finding in findings if finding["sample_id"] in available_ids]
        kept, excluded, stats = protect(rows, near_same_dataset, visual)
        assert held_out == {row["sample_id"] for row in kept if row["split"] == "test"}
        fields = tuple(kept[0])
        write_rows(folder / "leakage_filtered_manifest.csv", fields, kept)
        write_rows(folder / "leakage_review_exclusions.csv", fields, excluded)
        chart(kept, folder, "leakage_filtered_distribution.png")
        classes = {row["class_name"] for row in kept}
        by_split = {split: Counter(r["class_name"] for r in kept if r["split"] == split) for split in SPLITS}
        summary[dataset] = {
            **stats, "kept": {split: sum(counts.values()) for split, counts in by_split.items()},
            "excluded": dict(Counter(row["split"] for row in excluded)),
            "missing_classes": {split: sorted(classes - counts.keys()) for split, counts in by_split.items()},
        }
    write_json(preview / "leakage_protection_summary.json", summary)


if __name__ == "__main__":
    main()
