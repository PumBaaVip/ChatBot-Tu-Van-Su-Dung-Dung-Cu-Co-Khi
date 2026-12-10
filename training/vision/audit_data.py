"""Build an audited MECH AI dataset preview without changing the runtime data."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path, PureWindowsPath
import random
import shutil

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[2]
STAGING = ROOT / ".data_staging"
DATASETS = ("dataset_1", "dataset_2", "dataset_3")
SPLITS = ("train", "val", "test")
QUARANTINE = "quarantine"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_backup(origin, backup):
    """Verify complete copies, including files in the raw and checkpoint trees."""
    summary = {}
    for directory in ("data", "models", "results"):
        originals = {path.relative_to(origin) for path in (origin / directory).rglob("*") if path.is_file()}
        copies = {path.relative_to(backup) for path in (backup / directory).rglob("*") if path.is_file()}
        if originals != copies:
            raise ValueError(f"Backup file list differs for {directory}")

        def verify(relative):
            source, copy = origin / relative, backup / relative
            fingerprint = sha256(source)
            if fingerprint != sha256(copy):
                raise ValueError(f"Backup checksum differs: {relative}")
            return relative.as_posix(), source.stat().st_size, fingerprint

        with ThreadPoolExecutor(max_workers=6) as executor:
            verified = list(executor.map(verify, sorted(originals)))
        summary[directory] = {"files": len(verified), "bytes": sum(item[1] for item in verified)}
        write_rows(
            backup.parent / f"backup_{directory}_sha256.csv",
            ("path", "bytes", "sha256"),
            (dict(zip(("path", "bytes", "sha256"), item)) for item in verified),
        )
        print(f"{directory}: {len(verified)} verified copies", flush=True)
    write_json(backup.parent / "backup_verification.json", summary)


def canonical_labels(root):
    tools = load_json(root / "data/tools.json")
    config = load_json(Path(__file__).with_name("data_taxonomy.json"))
    tools["background_pebbles"] = {"name": "Sỏi (ảnh nền)", "name_en": "Pebbles"}
    owners = defaultdict(set)
    for tool_id, tool in tools.items():
        for label in tool.get("dataset_labels", ()):
            owners[label.casefold()].add(tool_id)
    owners["pebbels"].add("background_pebbles")
    mappings = {}
    for dataset in DATASETS:
        baseline = load_json(root / "models" / dataset / "class_mapping.json")
        labels = {}
        for label, class_id in baseline["class_to_id"].items():
            matches = owners[label.casefold()]
            if len(matches) != 1:
                raise ValueError(f"Ambiguous or missing tool code: {dataset}/{label} -> {matches}")
            tool_id = next(iter(matches))
            labels[label] = {
                "class_id": class_id, "tool_id": tool_id, "name_vi": tools[tool_id]["name"],
                "name_en": tools[tool_id]["name_en"], "parent_id": config["parents"].get(tool_id),
            }
        mappings[dataset] = {**baseline, "class_metadata": labels}
    return mappings, config


@dataclass
class ImageSample:
    dataset: str
    split: str
    label: str
    source_image: str
    source_group: str
    path: Path | None
    old_path: str
    checksum: str = ""
    pixel_checksum: str = ""
    difference_hash: int = 0
    average_hash: int = 0
    width: int = 0
    height: int = 0
    issue: str = ""

    @property
    def sample_id(self):
        return hashlib.sha256(f"{self.dataset}\0{self.old_path}".encode()).hexdigest()[:24]


def locate_samples(root, dataset, mapping):
    dataset_dir = root / "data/processed" / dataset
    index = defaultdict(list)
    for path in dataset_dir.glob("*/*/*"):
        if path.is_file():
            index[(path.relative_to(dataset_dir).parts[0], path.name)].append(path)
    manifest = root / "data/splits" / dataset / "split_manifest.csv"
    seen = set()
    for row in read_rows(manifest):
        label, split, old_path = row["class_name"], row["split"], row["processed_path"]
        if label not in mapping["class_metadata"] or split not in SPLITS or old_path in seen:
            raise ValueError(f"Invalid manifest row: {dataset}/{split}/{label}/{old_path}")
        seen.add(old_path)
        paths = index.get((split, PureWindowsPath(old_path).name), ())
        path = paths[0] if len(paths) == 1 else None
        issue = "" if path else "missing_path" if not paths else "ambiguous_path"
        # Dataset 2's image basenames are reused across different class folders.
        source = row["source_image"]
        group = f"{label}/{source}" if dataset == "dataset_2" else source
        yield ImageSample(dataset, split, label, source, group, path, old_path, issue=issue)


def perceptual_hashes(image):
    grayscale = image.convert("L")
    diff = list(grayscale.resize((9, 8), Image.Resampling.LANCZOS).getdata())
    avg = list(grayscale.resize((8, 8), Image.Resampling.LANCZOS).getdata())
    threshold = sum(avg) / len(avg)
    difference = sum(
        (diff[row * 9 + col] > diff[row * 9 + col + 1]) << (row * 8 + col)
        for row in range(8) for col in range(8)
    )
    return difference, sum((value > threshold) << bit for bit, value in enumerate(avg))


def inspect_image(sample):
    if sample.path is None:
        return sample
    try:
        content = sample.path.read_bytes()
        sample.checksum = hashlib.sha256(content).hexdigest()
        with Image.open(BytesIO(content)) as encoded:
            encoded.verify()
        with Image.open(BytesIO(content)) as encoded:
            image = ImageOps.exif_transpose(encoded).convert("RGB")
            sample.width, sample.height = image.size
            if min(image.size) < 32:
                sample.issue = "small_image"
                return sample
            sample.pixel_checksum = hashlib.sha256(
                f"{image.width}x{image.height}:".encode() + image.tobytes(),
            ).hexdigest()
            sample.difference_hash, sample.average_hash = perceptual_hashes(image)
    except (OSError, ValueError, Image.DecompressionBombError):
        sample.issue = "invalid_image"
    return sample


def select_duplicates(samples):
    """Preserve the original test split and quarantine exact duplicates in the preview."""
    groups = defaultdict(list)
    for sample in samples:
        if sample.pixel_checksum:
            groups[sample.pixel_checksum].append(sample)
    duplicate_groups = []
    for digest, group in groups.items():
        if len(group) < 2:
            continue
        by_dataset = defaultdict(list)
        for sample in group:
            by_dataset[sample.dataset].append(sample)
        for members in by_dataset.values():
            ordered = sorted(members, key=lambda sample: (-SPLITS.index(sample.split), sample.old_path))
            conflict = len({s.label for s in ordered}) > 1
            for index, sample in enumerate(ordered):
                if sample.split != "test" and (index or conflict):
                    sample.issue = "exact_label_conflict" if conflict else "exact_duplicate"
        duplicate_groups.append({
            "pixel_sha256": digest,
            "members": [
                {"id": s.sample_id, "dataset": s.dataset, "split": s.split, "label": s.label, "issue": s.issue}
                for s in group
            ],
        })
    return duplicate_groups


def near_pairs(samples):
    """Find close dHash/aHash pairs for review, without treating a match as proof."""
    buckets = defaultdict(list)
    for sample in samples:
        if sample.issue or not sample.pixel_checksum:
            continue
        bands = [(band, (sample.difference_hash >> (band * 16)) & 0xFFFF) for band in range(4)]
        possible = {peer.sample_id: peer for band in bands for peer in buckets[band]}
        for peer in possible.values():
            needs_review = (
                peer.dataset != sample.dataset or peer.split != sample.split or peer.label != sample.label
            )
            if not needs_review or peer.pixel_checksum == sample.pixel_checksum:
                continue
            distance = (peer.difference_hash ^ sample.difference_hash).bit_count()
            avg_distance = (peer.average_hash ^ sample.average_hash).bit_count()
            if distance <= 3 and avg_distance <= 4:
                yield peer, sample, distance, avg_distance
        for band in bands:
            buckets[band].append(sample)


def manifest_row(sample, root, output, label):
    staged_path = ""
    if sample.path and not sample.issue:
        destination = output / sample.dataset / "images" / sample.split / label["tool_id"] / f"{sample.sample_id}.jpg"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copyfile(sample.path, destination)
        elif sha256(destination) != sample.checksum:
            raise ValueError(f"Staged image differs from input: {destination}")
        staged_path = destination.relative_to(root).as_posix()
    return {
        "sample_id": sample.sample_id, "split": sample.split, "class_name": sample.label,
        **label, "processed_path": staged_path,
        "source_processed_path": sample.path.relative_to(root).as_posix() if sample.path else "",
        "source_image": sample.source_image, "source_group": sample.source_group,
        "sha256": sample.checksum, "pixel_sha256": sample.pixel_checksum,
        "width": sample.width, "height": sample.height, "origin": "baseline",
        "status": QUARANTINE if sample.issue else "accepted", "issue": sample.issue,
    }


def chart(rows, output, filename="class_distribution.png"):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    counts = Counter((row["class_name"], row["split"]) for row in rows)
    labels = sorted({row["class_name"] for row in rows})
    fig = Figure(figsize=(10, 0.34 * len(labels) + 2), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    base = [0] * len(labels)
    for split, color in zip(SPLITS, ("#1d4ed8", "#059669", "#d97706")):
        values = [counts[label, split] for label in labels]
        ax.barh(labels, values, left=base, label=split, color=color)
        base = [x + y for x, y in zip(base, values)]
    ax.set(xlabel="Processed samples", title=f"{output.name}: staged class distribution")
    ax.invert_yaxis()
    ax.legend()
    fig.savefig(output / filename, dpi=140)


def run_audit(root, output):
    mappings, config = canonical_labels(root)
    output.mkdir(parents=True, exist_ok=True)
    samples = []
    for dataset, mapping in mappings.items():
        with ThreadPoolExecutor(max_workers=8) as executor:
            scanned = list(executor.map(inspect_image, locate_samples(root, dataset, mapping)))
        samples.extend(scanned)
        print(f"{dataset}: {len(scanned)} inspected", flush=True)
    duplicates = select_duplicates(samples)
    write_json(output / "exact_duplicate_groups.json", duplicates)
    near_counts = Counter()
    near_fields = ("left_id", "right_id", "scope", "left_dataset", "right_dataset",
                   "left_split", "right_split", "left_label", "right_label", "dhash", "ahash")

    def near_rows():
        for left, right, difference, average in near_pairs(samples):
            scope = "cross_dataset" if left.dataset != right.dataset else (
                "cross_split" if left.split != right.split else "cross_label"
            )
            near_counts[scope] += 1
            yield dict(zip(near_fields, (
                left.sample_id, right.sample_id, scope, left.dataset, right.dataset, left.split,
                right.split, left.label, right.label, difference, average,
            )))

    write_rows(output / "near_duplicate_review.csv", near_fields, near_rows())
    report = {"datasets": {}, "exact_groups": len(duplicates), "near_candidates": dict(near_counts)}
    for dataset, mapping in mappings.items():
        folder = output / dataset
        folder.mkdir(exist_ok=True)
        records = [manifest_row(s, root, output, mapping["class_metadata"][s.label])
                   for s in samples if s.dataset == dataset]
        accepted = [row for row in records if row["status"] == "accepted"]
        test = [row for row in records if row["split"] == "test"]
        if any(row["status"] != "accepted" for row in test):
            raise ValueError(f"Original test split has an unreadable image: {dataset}")
        fields = tuple(records[0])
        write_rows(folder / "normalized_manifest.csv", fields, accepted)
        write_rows(folder / "baseline_test_manifest.csv", fields, test)
        write_rows(folder / "quarantine.csv", fields, (r for r in records if r["issue"]))
        write_rows(folder / "extended_test_manifest.csv", fields, ())
        write_json(folder / "class_mapping.json", mapping)
        chart(accepted, folder)

        parent_ids = set(config["parents"].values()) | {
            entry[2] for entry in config["candidates"][dataset].values() if entry[2]
        }
        rng = random.Random(42)
        review = []
        for label, metadata in mapping["class_metadata"].items():
            if metadata["tool_id"] not in parent_ids:
                continue
            for split in SPLITS:
                pool = [r for r in accepted if r["class_name"] == label and r["split"] == split]
                review.extend(rng.sample(pool, min(8, len(pool))))
        write_rows(folder / "parent_label_review_sample.csv", fields, review)
        by_class = Counter((r["class_name"], r["split"]) for r in accepted)
        write_rows(
            folder / "class_counts.csv", ("class_name", *SPLITS, "total"),
            ({"class_name": label, **{s: by_class[label, s] for s in SPLITS},
              "total": sum(by_class[label, s] for s in SPLITS)} for label in mapping["class_to_id"]),
        )
        source_splits = defaultdict(set)
        for row in accepted:
            source_splits[row["source_group"]].add(row["split"])
        report["datasets"][dataset] = {
            "original_classes": mapping["num_classes"], "original_samples": len(records),
            "original_source_groups": len({row["source_group"] for row in records}),
            "accepted_splits": dict(Counter(r["split"] for r in accepted)),
            "quarantined": dict(Counter(r["issue"] for r in records if r["issue"])),
            "cross_split_source_groups": sum(len(s) > 1 for s in source_splits.values()),
            "parent_review_samples": len(review), "new_samples": 0,
        }
    write_json(output / "audit_summary.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-backup", "audit"))
    args = parser.parse_args()
    if args.command == "verify-backup":
        verify_backup(ROOT, STAGING / "baseline")
    else:
        run_audit(ROOT, STAGING / "review")


if __name__ == "__main__":
    main()
