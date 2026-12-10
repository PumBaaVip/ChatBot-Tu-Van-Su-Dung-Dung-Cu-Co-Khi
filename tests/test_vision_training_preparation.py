import hashlib

import pytest
from PIL import Image
import torch
from torch import nn

from training.vision.audit_data import sha256
from training.vision.data_preflight import validate_manifest, validate_mapping
from training.vision.finetune import transfer_weights
from training.vision.restore_dataset3 import move_backsaw_groups


def test_classifier_transfer_remaps_rows_and_preserves_new_initialization():
    new = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 3))
    old = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    labels = {"Saw": 0, "Drill": 1}
    expanded = {"Drill": 0, "Saw": 1, "Calipers": 2}
    untouched = new[1].weight[2].detach().clone()
    assert transfer_weights(new, old.state_dict(), labels, expanded) == 2
    torch.testing.assert_close(new[0].weight, old[0].weight)
    torch.testing.assert_close(new[1].weight[0], old[1].weight[1])
    torch.testing.assert_close(new[1].weight[1], old[1].weight[0])
    torch.testing.assert_close(new[1].weight[2], untouched)


def test_preflight_checks_paths_bytes_and_cross_split_pixels(tmp_path):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    Image.new("RGB", (32, 32), "blue").save(first)
    second.write_bytes(first.read_bytes())
    digest = sha256(first)
    pixels = hashlib.sha256(b"32x32:" + Image.new("RGB", (32, 32), "blue").tobytes()).hexdigest()
    mapping = {"num_classes": 1, "class_to_id": {"Saw": 0}, "id_to_class": {"0": "Saw"},
               "class_metadata": {"Saw": {"class_id": 0, "tool_id": "saw", "name_vi": "Cưa", "name_en": "Saw"}}}
    rows = [{"sample_id": str(i), "split": split, "class_name": "Saw", "class_id": 0, "tool_id": "saw",
             "processed_path": path.name, "source_group": str(i), "similarity_group": str(i),
             "pixel_sha256": pixels, "sha256": digest}
            for i, (split, path) in enumerate((("train", first), ("test", second)))]
    leaks, conflicts = validate_manifest(tmp_path, rows, mapping)
    assert ("pixel_sha256", pixels) in leaks and not conflicts
    second.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        validate_manifest(tmp_path, rows, mapping)
    mapping["id_to_class"] = {"0": "Wrong"}
    with pytest.raises(AssertionError, match="reverse"):
        validate_mapping(mapping)


def test_backsaw_moves_whole_groups_and_never_moves_test():
    rows = [{"class_name": "Backsaw", "sample_id": str(i), "similarity_group": str(i),
             "split": "val", "protected_split": "val"} for i in range(5)]
    rows.append({"class_name": "Drill", "sample_id": "drill", "similarity_group": "0",
                 "split": "val", "protected_split": "val"})
    rows.append({"class_name": "Backsaw", "sample_id": "test", "similarity_group": "test",
                 "split": "test", "protected_split": "test"})
    moves = move_backsaw_groups(rows)
    assert len(moves) == 2
    assert all(move["previous_split"] == "val" for move in moves)
    assert {r["sample_id"]: r["split"] for r in rows}["drill"] == "val"
    assert {r["sample_id"]: r["split"] for r in rows}["test"] == "test"

