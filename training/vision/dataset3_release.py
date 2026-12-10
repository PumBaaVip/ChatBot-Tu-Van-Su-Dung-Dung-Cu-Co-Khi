"""Assemble an auditable Dataset 3 candidate from approved, provenance-listed photos."""
from __future__ import annotations

from collections import Counter, defaultdict
import math

from training.vision.audit_data import ROOT, SPLITS, STAGING, ImageSample, chart, inspect_image, load_json, read_rows, write_json, write_rows
from training.vision.commons_inventory import LICENSE
from training.vision.data_preflight import coverage, local_image, validate_manifest
from training.vision.restore_dataset3 import inspect_historical, strong_match


HERE = STAGING / "dataset3_priority"
BASE = STAGING / "recovery" / "dataset_3"
TARGET = dict(zip(SPLITS, (.70, .15, .15)))
MIN_GROUPS = dict(zip(SPLITS, (10, 5, 5)))


def select_split(labels, allowed, groups):
    def score(split):
        deficits = [max(0, MIN_GROUPS[split] - len(groups[label, split])) / MIN_GROUPS[split]
                    for label in labels]
        proportion_deficit = sum(
            TARGET[split] * (1 + sum(len(groups[label, key]) for key in SPLITS)) - len(groups[label, split])
            for label in labels
        )
        return sum(deficits), proportion_deficit, -SPLITS.index(split)
    return max(allowed, key=score)


def group_captures(items):
    """Connect visually linked originals before assigning any of them to a split."""
    leaders = list(range(len(items)))

    def find(index):
        while leaders[index] != index:
            leaders[index] = leaders[leaders[index]]
            index = leaders[index]
        return index

    def join(a, b):
        left, right = sorted((find(a), find(b)))
        leaders[right] = left

    owners, matches = {}, []
    for i, (row, sample) in enumerate(items):
        group = row["source_group"]
        if group in owners:
            join(i, owners[group])
        owners[group] = i
        for j in range(i):
            other = items[j][1]
            if strong_match(sample, other):
                join(i, j)
                matches.append({"left": sample.sample_id, "right": other.sample_id,
                                "exact": sample.pixel_checksum == other.pixel_checksum})
    groups = defaultdict(list)
    for i, item in enumerate(items):
        groups[find(i)].append(item)
    return groups.values(), matches


def balance_train_val(rows):
    """Move eligible legacy Validation groups toward Train without touching Test."""
    totals = Counter(row["class_name"] for row in rows)
    train_counts = Counter(row["class_name"] for row in rows if row["split"] == "train")
    by_split = defaultdict(set)
    available = defaultdict(list)
    for row in rows:
        label, split, group = (row[key] for key in ("class_name", "split", "similarity_group"))
        by_split[label, split].add(group)
        if split == "val":
            available[group].append(row)
    floors = {
        label: max(MIN_GROUPS["val"], math.ceil(TARGET["val"] * sum(len(by_split[label, s]) for s in SPLITS)))
        for label in totals
    }
    total_train = sum(train_counts.values())
    target_train = round(TARGET["train"] * len(rows))
    moves = []
    while available:
        best = None
        for group, members in available.items():
            labels = {row["class_name"] for row in members}
            if any(row["origin"] != "baseline" for row in members):
                continue
            if any(len(by_split[label, "val"]) <= floors[label] for label in labels):
                continue
            restores_coverage = sum(len(by_split[label, "train"]) < MIN_GROUPS["train"] for label in labels)
            if not restores_coverage and total_train >= target_train:
                continue
            by_label = Counter(row["class_name"] for row in members)
            gain = sum(
                abs(TARGET["train"] * totals[label] - train_counts[label])
                - abs(TARGET["train"] * totals[label] - train_counts[label] - count)
                for label, count in by_label.items()
            )
            if not restores_coverage and gain <= 0:
                continue
            score = (restores_coverage, gain, -abs(target_train - total_train - len(members)), group)
            if best is None or score > best[0]:
                best = score, group, members, labels
        if best is None:
            break
        _, group, members, labels = best
        del available[group]
        for label in labels:
            by_split[label, "val"].remove(group)
            by_split[label, "train"].add(group)
        for row in members:
            row["split"] = row["protected_split"] = "train"
            train_counts[row["class_name"]] += 1
            moves.append({"sample_id": row["sample_id"], "class_name": row["class_name"],
                          "similarity_group": group, "previous_split": "val", "split": "train"})
        total_train += len(members)
    return moves


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    mapping = load_json(BASE / "class_mapping.json")
    prior = read_rows(BASE / "recovered_manifest.csv")
    legacy = read_rows(STAGING / "review/dataset_3/baseline_test_manifest.csv")
    seeds = [row for row in prior if row["split"] != "test"] + read_rows(BASE / "independent_test_pilot.csv")
    known = {}
    for row in seeds:
        if row["origin"].startswith("external"):
            sample = inspect_image(ImageSample(
                "dataset_3", row["split"], row["class_name"], row["source_image"], row["source_group"],
                local_image(ROOT, row["processed_path"]), row["processed_path"],
            ))
            known[sample.sample_id] = (row, sample)
    audit = []
    new = []
    for row in read_rows(HERE / "reviewed_intake.csv"):
        if row["decision"] != "admit":
            audit.append({**row, "action": "held_for_review", "split": ""})
            continue
        choices = set(row["allowed_splits"].split("|"))
        if row["class_name"] not in mapping["class_to_id"] or not choices or not choices <= set(SPLITS):
            raise ValueError(f"Invalid intake split or label: {row}")
        if not row["source_url"].startswith("https://") or not row["source_group"] or not row["review_note"]:
            raise ValueError("Source provenance or visual review missing")
        if not (LICENSE.fullmatch(row["license_url"]) or row["license"] in {"Public domain", "Apache-2.0"}):
            raise ValueError(f"Unverified license: {row['license']}")
        path = local_image(ROOT, row["processed_path"])
        if not path.is_relative_to((HERE / "sources").resolve()):
            raise ValueError("Intake image is outside the staging sources")
        sample = inspect_image(ImageSample(
            "dataset_3", "candidate", row["class_name"], row["source_image"], row["source_group"],
            path, row["processed_path"],
        ))
        if sample.issue:
            audit.append({**row, "action": sample.issue, "split": ""})
        else:
            new.append((row, sample))
    historical, checked = inspect_historical([sample for _, sample in new])
    historic_matches = [{"sample_id": key, "historical_sample_id": other}
                        for key, refs in historical.items() for other in refs]
    write_rows(HERE / "intake_historical_matches.csv", ("sample_id", "historical_sample_id"), historic_matches)
    eligible = []
    for row, sample in new:
        if historical[sample.sample_id] or any(strong_match(sample, previous) for _, previous in known.values()):
            audit.append({**row, "action": "possible_overlap_with_existing", "split": ""})
        else:
            eligible.append((row, sample))
    groups, pair_matches = group_captures(eligible)
    write_rows(HERE / "intake_pair_matches.csv", ("left", "right", "exact"), pair_matches)
    assigned = defaultdict(set)
    for row in seeds:
        assigned[row["class_name"], row["split"]].add(row["similarity_group"])
    group_order = sorted(groups, key=lambda group: (
        min(len(row["allowed_splits"].split("|")) for row, _ in group),
        min(sample.sample_id for _, sample in group),
    ))
    fields = tuple(prior[0])
    added = []
    for group in group_order:
        choices = set.intersection(*(set(row["allowed_splits"].split("|")) for row, _ in group))
        labels = {row["class_name"] for row, _ in group}
        contradictory = len(labels) > 1 and any(
            a.pixel_checksum == b.pixel_checksum and left["class_name"] != right["class_name"]
            for i, (left, a) in enumerate(group) for right, b in group[:i]
        )
        if not choices or contradictory:
            audit.extend({**row, "action": "conflicting_group", "split": ""} for row, _ in group)
            continue
        split = select_split(labels, choices, assigned)
        group_key = "new:" + min(sample.sample_id for _, sample in group)
        retained_labels = set()
        for row, sample in sorted(group, key=lambda item: item[1].sample_id):
            label = row["class_name"]
            if label in retained_labels:
                audit.append({**row, "action": "related_view_not_counted", "split": split})
                continue
            retained_labels.add(label)
            assigned[label, split].add(group_key)
            result = dict.fromkeys(fields, "")
            result.update({
                **{key: row[key] for key in (
                    "source_image", "source_group", "processed_path", "source_url",
                    "original_url", "license", "license_url", "author", "review_note",
                )},
                **mapping["class_metadata"][label],
                "sample_id": sample.sample_id, "split": split, "class_name": label,
                "sha256": sample.checksum, "pixel_sha256": sample.pixel_checksum, "width": sample.width,
                "height": sample.height, "origin": "external_independent" if split == "test" else "external_recovery",
                "status": "accepted", "similarity_group": group_key, "protected_split": split,
            })
            added.append(result)
            audit.append({**row, "action": "admitted", "split": split})
    previous = {row["class_name"]: row for row in coverage(seeds, mapping["class_to_id"])}
    final = seeds + added
    moves = balance_train_val(final)
    freeze = {row["sha256"] for row in legacy}
    if any(row["sha256"] in freeze for row in final):
        raise ValueError("Historical Test asset entered the new portfolio")
    leaks, conflicts = validate_manifest(ROOT, final, mapping)
    if leaks or conflicts:
        raise ValueError(f"Draft leakage or conflicting labels: {leaks}, {conflicts}")
    counts = coverage(final, mapping["class_to_id"])
    raw = {row["class_name"]: row for row in read_rows(HERE / "original_by_class.csv")}
    normalized = read_rows(STAGING / "review/dataset_3/normalized_manifest.csv")
    old_labels = {row["sample_id"]: row["class_name"] for row in normalized}
    near = read_rows(STAGING / "recovery/pair_assessment.csv")
    involved = {side for row in near for side in (row["left_id"], row["right_id"]) if side in old_labels}
    near_counts = Counter(old_labels[key] for key in involved)
    crops = Counter(row["class_name"] for row in normalized)
    additions = Counter(row["class_name"] for row in added)
    stats = []
    for row in counts:
        label = row["class_name"]
        gaps = {f"{split}_independent_gap": max(0, MIN_GROUPS[split] - row[f"{split}_groups"]) for split in SPLITS}
        stats.append({
            **raw[label], "decoded_legacy_crops": crops[label], "legacy_suspected_near_duplicate_crops": near_counts[label],
            **{f"before_{s}_images": previous[label][f"{s}_images"] for s in SPLITS},
            **{f"before_{s}_groups": previous[label][f"{s}_groups"] for s in SPLITS},
            **row, "new_intake_images": additions[label], **gaps,
            "minimum_additional_independent_photos": sum(gaps.values()),
            "gap_to_300_groups_reference": max(0, 300 - sum(row[f"{split}_groups"] for split in SPLITS)),
            "coverage_status": "needs_more_independent_groups" if any(gaps.values()) else "passes_screen",
        })
    excluded = "Gun"
    stats.append({
        **dict.fromkeys(stats[0], ""), **raw[excluded], "decoded_legacy_crops": crops[excluded],
        "legacy_suspected_near_duplicate_crops": near_counts[excluded], "coverage_status": "historical_outside_tool_scope",
    })
    missing = [row["class_name"] for row in stats if row["coverage_status"] == "needs_more_independent_groups"]
    distribution = Counter(row["split"] for row in final)
    write_rows(HERE / "class_report.csv", tuple(stats[0]), stats)
    write_rows(HERE / "intake_audit.csv", tuple(audit[0]), audit)
    write_rows(HERE / "draft_manifest.csv", fields, final)
    write_rows(HERE / "independent_test_candidate.csv", fields, (r for r in final if r["split"] == "test"))
    write_rows(HERE / "rebalance_movements.csv",
               ("sample_id", "class_name", "similarity_group", "previous_split", "split"), moves)
    write_json(HERE / "class_mapping.json", mapping)
    chart(final, HERE, "draft_class_distribution.png")
    write_json(HERE / "readiness.json", {
        "status": "NOT READY" if missing else "PASSES_GROUP_SCREEN",
        "target_split_ratios": TARGET, "group_screen_minimums": MIN_GROUPS,
        "historical_test_sha256_overlap": 0, "detected_split_leaks": len(leaks),
        "decoded_pixel_label_conflicts": len(conflicts),
        "missing_group_screen": missing, "historical_images_compared": checked,
        "new_images_admitted": len(added), "split_counts": dict(distribution),
        "rebalanced_legacy_images": len(moves),
        "rebalanced_legacy_groups": len({row["similarity_group"] for row in moves}),
        "missing_test_classes": [row["class_name"] for row in counts if not row["test_images"]],
        "test_locked": False,
    })


if __name__ == "__main__":
    main()
