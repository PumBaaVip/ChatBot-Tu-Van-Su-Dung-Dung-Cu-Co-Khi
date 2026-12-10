"""Collect licensed candidate originals for missing Dataset 3 groups."""
from __future__ import annotations

import argparse
import hashlib
from urllib.error import HTTPError
from urllib.parse import urlparse

from training.vision.audit_data import STAGING, write_json
from training.vision.commons_inventory import catalog_class, read_url


CATEGORIES = {
    "Backsaw": ["Back saws"], "Drill": ["Handheld powered drills", "Cordless drills"],
    "Handsaw": ["Hand saws", "Pad saws"], "Ratchet": ["Ratchet wrenches", "Socket wrenches"],
    "Gas wrench": ["Pipe wrenches"], "Calipers": ["Vernier calipers"],
    "Adjustable spanner": ["Adjustable wrenches"], "Wrench": ["Combination wrenches", "Open-end wrenches"],
    "Cutting pliers": ["Diagonal pliers"], "Needle-nose pliers": ["Needle-nose pliers"],
    "Pliers": ["Combination pliers"], "Hammer": ["Claw hammers"],
    "Screwdriver": ["Screwdrivers"], "Tape measure": ["Tape measures"],
    "Utility knife": ["Utility knives"],
}
LIMIT_BYTES = 5 * 1024**2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", choices=CATEGORIES, action="append")
    parser.add_argument("--per-class", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.per_class <= 30:
        parser.error("--per-class must be in 1..30")
    output = STAGING / "dataset3_priority" / "sources" / "commons"
    output.mkdir(parents=True, exist_ok=True)
    for label in args.label or list(CATEGORIES):
        listed, errors, candidates = catalog_class(CATEGORIES[label])
        previous = STAGING / "recovery" / "external"
        chosen = set()
        downloads = tries = rate_limits = 0
        candidates.sort(key=lambda item: (
            item["status"] != "requires_visual_and_provenance_review",
            any(token in item["title"].lower() for token in ("illustration", "drawing", "logo", "patent", "icon")),
            not bool(item["author"]), hashlib.sha256(item["title"].encode()).hexdigest(),
        ))
        for item in candidates:
            path = output / f"{item['page_id']}.jpg"
            author = item["author"].casefold().strip() or item["title"]
            if path.is_file():
                item["path"] = path.relative_to(STAGING).as_posix()
                chosen.add(author)
                continue
            if (
                downloads >= args.per_class or tries >= args.per_class * 2 or rate_limits >= 2
                or item["status"] != "requires_visual_and_provenance_review"
                or item["mime"] != "image/jpeg" or item["bytes"] > LIMIT_BYTES or author in chosen
                or urlparse(item["original_url"]).hostname != "upload.wikimedia.org"
                or (previous / path.name).exists()
            ):
                continue
            tries += 1
            try:
                content = read_url(item["original_url"], LIMIT_BYTES)
                if hashlib.sha1(content).hexdigest() != item["sha1"]:
                    raise ValueError("Source SHA-1 mismatch")
                path.write_bytes(content)
                item["path"] = path.relative_to(STAGING).as_posix()
                chosen.add(author)
                downloads += 1
            except (OSError, ValueError) as exc:
                item["download_error"] = str(exc)
                rate_limits += isinstance(exc, HTTPError) and exc.code == 429
        write_json(output / f"{label}_catalog.json", {
            "label": label, "listed": listed, "categories": CATEGORIES[label], "errors": errors, "files": candidates,
        })
        print(label, listed, len(candidates), downloads, errors, flush=True)


if __name__ == "__main__":
    main()
