"""Stage provenance-reviewed recovery images and a separate independent test pilot."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib

from training.vision.audit_data import (
    DATASETS, ROOT, STAGING, ImageSample, chart, inspect_image, load_json, read_rows, write_json, write_rows,
)
from training.vision.commons_inventory import LICENSE
from training.vision.data_preflight import coverage, local_image, validate_manifest


def move_backsaw_groups(rows):
    """Move whole Validation groups into Train, preserving Validation coverage."""
    by_group = defaultdict(list)
    for row in rows:
        if row["split"] == "val":
            by_group[row["similarity_group"]].append(row)
    remaining = Counter(label for group in by_group.values() for label in {r["class_name"] for r in group})
    moves = []
    candidates = sorted(by_group.items(), key=lambda item: (len(item[1]), item[0]))
    for key, group in candidates:
        labels = {row["class_name"] for row in group}
        if "Backsaw" not in labels or remaining["Backsaw"] <= 3 or any(remaining[label] <= 1 for label in labels):
            continue
        remaining.subtract(labels)
        for row in group:
            row["split"] = "train"
            row["protected_split"] = "train"
            moves.append({"sample_id": row["sample_id"], "similarity_group": key,
                          "class_name": row["class_name"], "previous_split": "val", "split": "train"})
    return moves


def strong_match(left, right):
    return left.pixel_checksum == right.pixel_checksum or (
        (left.difference_hash ^ right.difference_hash).bit_count() <= 3
        and (left.average_hash ^ right.average_hash).bit_count() <= 4
    )


def inspect_historical(candidates):
    """Compare every admitted original with the normalized historical portfolios."""
    path_rows = [
        row for ds in DATASETS
        for row in read_rows(STAGING / "review" / ds / "normalized_manifest.csv")
    ]
    matches = defaultdict(list)

    def inspect(row):
        reference = inspect_image(ImageSample(
            "historical", row["split"], row["class_name"], row["source_image"], row["source_group"],
            local_image(ROOT, row["processed_path"]), row["processed_path"],
        ))
        return row["sample_id"], [candidate.sample_id for candidate in candidates
                                  if not reference.issue and strong_match(candidate, reference)]

    if candidates:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for history_id, candidate_ids in pool.map(inspect, path_rows):
                for candidate_id in candidate_ids:
                    matches[candidate_id].append(history_id)
    return matches, len(path_rows)


def main():
    recovery = STAGING / "recovery"
    ds = recovery / "dataset_3"
    external = recovery / "external"
    rows = read_rows(ds / "working_manifest.csv")
    fields = (*rows[0], "source_url", "original_url", "license", "license_url", "author", "review_note")
    mapping = load_json(ds / "class_mapping.json")
    metadata = {p["filename"]: p for category in load_json(external / "downloads.json") for p in category["samples"]}
    targeted = external / "targeted_photos.json"
    if targeted.exists():
        metadata.update({p["filename"]: p for p in load_json(targeted) if p.get("filename")})
    reviewed = read_rows(external / "reviewed_photos.csv")
    candidates = {}
    for entry in reviewed:
        if entry["split"] not in ("train", "val", "test"):
            continue
        photo = metadata[entry["filename"]]
        if photo["label"] != entry["class_name"] or photo["label"] not in mapping["class_to_id"]:
            raise ValueError(f"Unmapped reviewed label: {entry['filename']}")
        if not photo["source_url"] or not (LICENSE.fullmatch(photo["license_url"]) or photo["license"] == "Public domain"):
            raise ValueError(f"Unverified source license: {entry['filename']}")
        path = external / entry["filename"]
        if hashlib.sha1(path.read_bytes()).hexdigest() != photo["sha1"]:
            raise ValueError(f"Source bytes differ: {entry['filename']}")
        relative = path.relative_to(ROOT).as_posix()
        sample = inspect_image(ImageSample(
            "dataset_3", entry["split"], entry["class_name"], photo["source_url"], entry["source_group"],
            path, relative,
        ))
        if sample.issue:
            raise ValueError(f"{sample.issue}: {entry['filename']}")
        candidates[sample.sample_id] = (sample, photo, entry["review_note"])
    matches, checked = inspect_historical([item[0] for item in candidates.values()])
    moves = move_backsaw_groups(rows)
    independent, added, rejected = [], [], []
    admitted = []
    for sample, photo, note in candidates.values():
        if matches[sample.sample_id] or any(strong_match(sample, prior) for prior in admitted):
            rejected.append({"file": photo["filename"], "historical_matches": matches[sample.sample_id],
                             "reason": "possible_duplicate"})
            continue
        admitted.append(sample)
        label = mapping["class_metadata"][sample.label]
        entry = dict.fromkeys(fields, "")
        entry.update({
            "sample_id": sample.sample_id, "split": sample.split, "class_name": sample.label, **label,
            "processed_path": sample.old_path, "source_image": photo["title"], "source_group": sample.source_group,
            "sha256": sample.checksum, "pixel_sha256": sample.pixel_checksum, "width": sample.width,
            "height": sample.height, "origin": "external_independent" if sample.split == "test" else "external_recovery",
            "status": "accepted", "original_source_group": sample.source_group, "underlying_source": sample.source_group,
            "similarity_group": sample.source_group, "protected_split": sample.split,
            **{key: photo[key] for key in ("source_url", "original_url", "license", "license_url", "author")},
            "review_note": note,
        })
        (independent if sample.split == "test" else added).append(entry)
    leaks, conflicts = validate_manifest(ROOT, rows + added + independent, mapping, decode=True)
    if leaks or conflicts:
        raise ValueError(f"Recovery candidate has leakage or conflicting labels: {leaks}, {conflicts}")
    write_rows(ds / "recovered_manifest.csv", fields, rows + added)
    write_rows(ds / "independent_test_pilot.csv", fields, independent)
    write_rows(ds / "group_movements.csv", ("sample_id", "similarity_group", "class_name", "previous_split", "split"), moves)
    counts = coverage(rows + added, mapping["class_to_id"])
    write_rows(ds / "recovered_coverage.csv", tuple(counts[0]), counts)
    chart(rows + added, ds, "recovered_distribution.png")
    write_json(ds / "recovery_summary.json", {
        "splits": dict(Counter(r["split"] for r in rows + added)),
        "moved_samples": len(moves), "moved_groups": len({r["similarity_group"] for r in moves}),
        "external_recovery_images": len(added), "independent_test_pilot": dict(Counter(r["class_name"] for r in independent)),
        "missing_classes": {s: [r["class_name"] for r in counts if not r[f"{s}_groups"]]
                            for s in ("train", "val", "test")},
        "classes_with_one_or_two_groups": {s: [r["class_name"] for r in counts if 0 < r[f"{s}_groups"] < 3]
                                           for s in ("train", "val", "test")},
        "historical_images_compared": checked, "external_candidates_flagged": rejected,
        "remaining_detected_leaks": 0, "independent_test_covers_all_classes": (
            {r["class_name"] for r in independent} == set(mapping["class_to_id"])
        ),
    })


if __name__ == "__main__":
    main()
