"""Count source exports, annotations and exact file duplicates from Dataset 3 Parquet."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from io import BytesIO

from PIL import Image

from training.vision.audit_data import ROOT, STAGING, load_json, write_json, write_rows
from training.vision.protect_data_splits import ROBOFLOW_SUFFIX


def main():
    import pyarrow.parquet as pq

    labels = list(load_json(ROOT / "models/dataset_3/class_mapping.json")["class_to_id"])
    box_fields = {label: label + "_bboxes" for label in labels}
    raw = defaultdict(Counter)
    stems = defaultdict(set)
    hashes = defaultdict(Counter)
    source_files, valid_files = 0, 0
    for shard in sorted((ROOT / "data/raw/dataset_3").rglob("*.parquet")):
        parquet = pq.ParquetFile(shard)
        for batch in parquet.iter_batches(columns=["image", "image_name", *box_fields.values()], batch_size=24):
            for row in batch.to_pylist():
                source_files += 1
                annotated = [label for label, key in box_fields.items() if row[key]]
                payload = row["image"]["bytes"]
                try:
                    with Image.open(BytesIO(payload)) as image:
                        image.verify()
                    with Image.open(BytesIO(payload)) as image:
                        image.load()
                except (OSError, ValueError, TypeError, Image.DecompressionBombError):
                    for label in annotated:
                        raw[label]["unreadable_source_files"] += 1
                    continue
                valid_files += 1
                digest = hashlib.sha256(payload).hexdigest()
                stem = ROBOFLOW_SUFFIX.sub("", row["image_name"])
                for label in annotated:
                    raw[label]["readable_export_files"] += 1
                    raw[label]["raw_boxes"] += len(row[box_fields[label]])
                    hashes[label][digest] += 1
                    stems[label].add(stem)
        print(shard.name, source_files, valid_files, flush=True)
    output = STAGING / "dataset3_priority"
    output.mkdir(parents=True, exist_ok=True)
    counts = []
    for label in labels:
        count = raw[label]
        counts.append({"class_name": label, "raw_export_files": count["readable_export_files"] + count["unreadable_source_files"],
                       "readable_export_files": count["readable_export_files"],
                       "unreadable_source_files": count["unreadable_source_files"], "raw_boxes": count["raw_boxes"],
                       "exact_raw_duplicate_files": sum(n - 1 for n in hashes[label].values()),
                       "distinct_raw_source_stems": len(stems[label])})
    write_rows(output / "original_by_class.csv", tuple(counts[0]), counts)
    write_json(output / "original_audit.json", {"parquet_image_rows": source_files, "readable_rows": valid_files,
               "unreadable_rows": source_files - valid_files, "class_counts": counts,
               "source_stems_are_a_proxy_not_a_count_of_independently_captured_originals": True})


if __name__ == "__main__":
    main()
