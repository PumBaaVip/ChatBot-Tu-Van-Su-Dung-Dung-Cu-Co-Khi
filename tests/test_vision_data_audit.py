from hashlib import sha256
import json

import pytest
from PIL import Image, PngImagePlugin

from training.vision.audit_data import (
    ROOT, ImageSample, canonical_labels, inspect_image, locate_samples, manifest_row,
    near_pairs, select_duplicates, verify_backup, write_rows,
)
from training.vision.commons_inventory import assess_page
from training.vision.protect_data_splits import protect


def sample(path, split="train", label="Hammer", dataset="dataset_2"):
    return ImageSample(dataset, split, label, path.name, path.name, path, str(path))


def test_split_manifest_resolves_renamed_directory(tmp_path):
    data = tmp_path / "data"
    manifest_dir = data / "splits/dataset_2"
    manifest_dir.mkdir(parents=True)
    path = data / "processed/dataset_2/train/Bua (Hammer)/100.jpg"
    path.parent.mkdir(parents=True)
    path.touch()
    fields = ("split", "class_name", "processed_path", "source_image")
    write_rows(manifest_dir / "split_manifest.csv", fields, [{
        "split": "train", "class_name": "Hammer",
        "processed_path": r"data\processed\dataset_2\train\Hammer\100.jpg", "source_image": "100.jpg",
    }])
    actual, = locate_samples(tmp_path, "dataset_2", {"class_metadata": {"Hammer": {}}})
    assert actual.path == path
    assert actual.source_group == "Hammer/100.jpg"


def test_inspection_distinguishes_bytes_pixels_and_invalid(tmp_path):
    first, second, corrupt = [tmp_path / name for name in ("a.png", "b.png", "c.png")]
    image = Image.new("RGB", (40, 40), "red")
    image.save(first)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("title", "Same pixels with metadata")
    image.save(second, pnginfo=metadata)
    corrupt.write_bytes(b"not an image")
    a, b, invalid = map(inspect_image, map(sample, (first, second, corrupt)))
    assert a.checksum != b.checksum
    assert a.pixel_checksum == b.pixel_checksum
    assert invalid.issue == "invalid_image"


def test_exact_conflict_quarantines_train_and_preserves_test(tmp_path):
    train = sample(tmp_path / "a.jpg", label="Hammer")
    val = sample(tmp_path / "b.jpg", split="val", label="Hammer")
    test = sample(tmp_path / "c.jpg", split="test", label="Rubber Mallet")
    outside = sample(tmp_path / "d.jpg", dataset="dataset_3")
    for item in (train, val, test, outside):
        item.pixel_checksum = "identical"
    groups = select_duplicates([train, val, test, outside])
    assert len(groups) == 1
    assert train.issue == val.issue == "exact_label_conflict"
    assert test.issue == outside.issue == ""


def test_near_matches_are_reported_for_review(tmp_path):
    train = sample(tmp_path / "a.jpg")
    test = sample(tmp_path / "b.jpg", split="test")
    reject = sample(tmp_path / "c.jpg", split="val")
    for index, item in enumerate((train, test, reject)):
        item.pixel_checksum = f"digest-{index}"
    test.difference_hash = 0b101
    test.average_hash = 0b11
    reject.average_hash = (1 << 64) - 1
    assert list(near_pairs([train, test, reject])) == [(train, test, 2, 2)]
    assert not train.issue and not test.issue


def test_staged_filename_is_stable_and_preserves_bytes(tmp_path):
    source = tmp_path / "source.jpg"
    Image.new("RGB", (40, 40), "blue").save(source)
    inspected = inspect_image(sample(source))
    output = tmp_path / ".data_staging" / "review"
    row = manifest_row(inspected, tmp_path, output, {"tool_id": "hammer_general"})
    staged = tmp_path / row["processed_path"]
    assert len(staged.stem) == 24
    assert staged.read_bytes() == source.read_bytes()
    assert row["sha256"] == sha256(source.read_bytes()).hexdigest()


def test_backup_verification_rejects_modified_files(tmp_path):
    origin, backup = tmp_path / "origin", tmp_path / "backup"
    for directory in (origin, backup):
        for subtree in ("data", "models", "results"):
            (directory / subtree).mkdir(parents=True)
            (directory / subtree / "file").write_bytes(b"original")
    verify_backup(origin, backup)
    assert json.loads((tmp_path / "backup_verification.json").read_text())["models"]["files"] == 1
    (backup / "models/file").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        verify_backup(origin, backup)


def test_canonical_labels_keep_baseline_ids():
    mappings, taxonomy = canonical_labels(ROOT)
    assert [mapping["num_classes"] for mapping in mappings.values()] == [24, 8, 16]
    assert mappings["dataset_3"]["class_metadata"]["Calipers"]["tool_id"] == "vernier_calipers"
    assert mappings["dataset_1"]["class_metadata"]["Claw Hammer"]["parent_id"] == "hammer_general"
    assert taxonomy["candidates"]["dataset_2"]["rubber_mallet"][2] == "hammer_general"


def test_commons_license_metadata_requires_reuse_permission():
    page = {"pageid": 1, "title": "File:Example.jpg", "imageinfo": [{
        "url": "https://upload.wikimedia.org/example.jpg", "descriptionurl": "https://commons.wikimedia.org/example",
        "width": 400, "height": 300, "mime": "image/jpeg", "size": 500,
        "extmetadata": {
            "Artist": {"value": "<a>Original photographer</a>"},
            "LicenseUrl": {"value": "https://creativecommons.org/licenses/by-sa/4.0/"},
            "LicenseShortName": {"value": "CC BY-SA 4.0"},
        },
    }]}
    assert assess_page(page)["status"] == "requires_visual_and_provenance_review"
    page["imageinfo"][0]["extmetadata"]["LicenseUrl"]["value"] = "https://creativecommons.org/licenses/by-nc/4.0/"
    assert assess_page(page)["status"] == "license_or_author_unverified"


def test_split_protection_joins_alternate_exports_and_near_matches():
    def row(sample_id, split, source):
        return {"sample_id": sample_id, "split": split, "source_group": source, "origin": "baseline"}

    records = [
        row("a", "train", "hammer_jpg.rf." + "a" * 32 + ".jpg"),
        row("b", "test", "hammer_jpg.rf." + "b" * 32 + ".jpg"),
        row("c", "val", "unrelated_filename.jpg"),
        row("d", "train", "independent.jpg"),
        row("e", "train", "icon.jpg"),
    ]
    accepted, excluded, report = protect(
        records, [{"left_id": "a", "right_id": "c"}],
        [{"sample_id": "e", "finding": "illustration"}],
    )
    assert {item["sample_id"] for item in accepted} == {"b", "d"}
    assert {item["sample_id"] for item in excluded} == {"a", "c", "e"}
    assert report["source_keys_across_splits"] == 1
    assert report["similarity_groups_across_splits"] == 1
