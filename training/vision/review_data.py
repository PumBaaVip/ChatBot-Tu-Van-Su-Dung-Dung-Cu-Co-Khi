"""Create contact sheets and a decode/duplicate report for staged photographs."""
from __future__ import annotations

from collections import Counter, defaultdict
import json

from PIL import Image, ImageDraw, ImageOps

from training.vision.audit_data import DATASETS, ROOT, STAGING, ImageSample, inspect_image, read_rows, write_json


def sheets(items, directory, start_name):
    directory.mkdir(parents=True, exist_ok=True)
    columns, rows = 6, 6
    page_size = columns * rows
    for start in range(0, len(items), page_size):
        page = items[start:start + page_size]
        canvas = Image.new("RGB", (columns * 176, ((len(page) + columns - 1) // columns) * 142), "#f1f5f9")
        draw = ImageDraw.Draw(canvas)
        for index, (path, name) in enumerate(page):
            x = (index % columns) * 176
            y = (index // columns) * 142
            with Image.open(path) as image:
                thumbnail = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), (168, 112))
            canvas.paste(thumbnail, (x + (176 - thumbnail.width) // 2, y + (112 - thumbnail.height) // 2))
            draw.text((x + 4, y + 115), name, fill="#0f172a")
        canvas.save(directory / f"{start_name}_{start // page_size + 1:02d}.png")


def check_acquisition():
    commons = STAGING / "commons"
    candidate_sheets = []
    commons_stats = defaultdict(Counter)
    baseline = {
        row["pixel_sha256"]
        for ds in DATASETS
        for name in ("normalized_manifest.csv", "quarantine.csv")
        for row in read_rows(STAGING / "review" / ds / name)
        if row["pixel_sha256"]
    }
    seen = set()
    seen_paths = set()
    rows = []
    for inventory in sorted(commons.glob("inventory*.jsonl")):
        with inventory.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                relative = item.get("download_path")
                if not relative or relative in seen_paths:
                    continue
                seen_paths.add(relative)
                path = ROOT / relative
                tool = item["tool_id"]
                sample = inspect_image(ImageSample(
                    item["dataset"], "candidate", tool, item["source_url"],
                    str(item["page_id"]), path, relative,
                ))
                issue = sample.issue
                if not issue and sample.pixel_checksum in baseline:
                    issue = "exact_duplicate_of_baseline"
                elif not issue and sample.pixel_checksum in seen:
                    issue = "exact_candidate_duplicate"
                if sample.pixel_checksum:
                    seen.add(sample.pixel_checksum)
                status = issue or "unapproved"
                commons_stats[tool][status] += 1
                rows.append({"dataset": item["dataset"], "tool_id": tool, "path": relative,
                             "source_url": item["source_url"], "sha256": sample.checksum, "status": status})
                if not sample.issue:
                    candidate_sheets.append((path, f"{tool[:22]}\n{item['page_id']}"))
    directory = commons / "contact_sheets"
    sheets(candidate_sheets, directory, "commons")
    write_json(commons / "sample_validation.json", {"by_class": commons_stats, "samples": rows})


def sample_near_matches(review):
    lookup = {
        row["sample_id"]: row
        for ds in DATASETS
        for row in read_rows(review / ds / "normalized_manifest.csv")
    }
    near = read_rows(review / "near_duplicate_review.csv")
    near.sort(key=lambda row: (int(row["dhash"]), int(row["ahash"]), row["left_id"]))
    for ds in DATASETS:
        rows = [row for row in near if row["left_dataset"] == ds and row["scope"] == "cross_split"]
        items = []
        shown = set()
        for row in rows:
            ids = row["left_id"], row["right_id"]
            if shown.intersection(ids):
                continue
            shown.update(ids)
            for sample_id in ids:
                item = lookup[sample_id]
                items.append((ROOT / item["processed_path"],
                              f"{item['tool_id']}\n{item['split']} {sample_id[:8]}"))
            if len(items) == 36:
                break
        sheets(items, review / ds / "contact_sheets", "near_cross_split")


def main():
    review = STAGING / "review"
    for ds in DATASETS:
        rows = read_rows(review / ds / "parent_label_review_sample.csv")
        items = [
            (ROOT / row["processed_path"], f"{row['tool_id']}\n{row['split']} {row['sample_id'][:8]}")
            for row in rows
        ]
        sheets(items, review / ds / "contact_sheets", "parent_review")
    sample_near_matches(review)
    if (STAGING / "commons" / "summary.json").is_file():
        check_acquisition()


if __name__ == "__main__":
    main()
