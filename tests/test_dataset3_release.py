from collections import defaultdict
from pathlib import Path

from training.vision.audit_data import ImageSample
from training.vision.dataset3_release import balance_train_val, group_captures, select_split


def test_split_respects_intake_restrictions_and_coverage_priority():
    groups = defaultdict(set)
    groups["Drill", "train"] = {str(i) for i in range(10)}
    groups["Drill", "val"] = {str(i) for i in range(5)}
    assert select_split({"Drill"}, {"train", "val", "test"}, groups) == "test"
    assert select_split({"Drill"}, {"train"}, groups) == "train"


def test_group_by_source_and_pixel_duplicate_transitively():
    def item(name, source, digest, fingerprint):
        sample = ImageSample("dataset_3", "candidate", "Backsaw", name, source, Path(name), name)
        sample.pixel_checksum = digest
        sample.difference_hash = sample.average_hash = fingerprint
        return {"source_group": source}, sample

    result, pairs = group_captures([
        item("one", "camera-session", "A", 0),
        item("two", "camera-session", "B", (1 << 64) - 1),
        item("three", "other-url", "B", (1 << 64) - 1),
    ])
    assert [len(group) for group in result] == [3]
    assert len(pairs) == 1 and pairs[0]["exact"]


def test_rebalance_moves_a_whole_group_without_weakening_validation_below_floor():
    rows = [
        {"sample_id": str(i), "class_name": "Gas wrench", "split": "val", "protected_split": "val",
         "origin": "baseline", "similarity_group": str(i)}
        for i in range(6)
    ]
    rows.extend([
        {**rows[0], "sample_id": "different-view"},
        {**rows[0], "sample_id": "test", "split": "test", "similarity_group": "held-out"},
    ])
    frozen = rows[-1].copy()
    moves = balance_train_val(rows)
    assert len({move["similarity_group"] for move in moves}) == 1
    assert len({r["similarity_group"] for r in rows if r["split"] == "val"}) == 5
    assert rows[-1] == frozen
    assert len({r["split"] for r in rows if r["similarity_group"] == "0"}) == 1
