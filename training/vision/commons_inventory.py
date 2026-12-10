"""Inventory reusable photographs from Wikimedia Commons for manual review."""
from __future__ import annotations

import argparse
from collections import Counter
from html import unescape
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen


COMMONS = "https://commons.wikimedia.org"
MAX_BYTES = 5 * 1024**2
USER_AGENT = "MECH-AI-Data-Audit/1.0 (research; Wikimedia Commons image provenance)"
LICENSE = re.compile(
    r"https?://creativecommons\.org/(?:licenses/(?:by|by-sa)/[1-4]\.0|publicdomain/(?:zero|mark)/1\.0)"
    r"(?:/deed(?:\.[a-z-]+)?)?/?$"
)


def read_url(url: str, limit: int) -> bytes:
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=25) as response:
                content = response.read(limit + 1)
            if len(content) > limit:
                raise ValueError("response exceeds size limit")
            return content
        except HTTPError as exc:
            if attempt == 2 or exc.code not in (502, 503, 504):
                raise
            retry_after = exc.headers.get("Retry-After", "")
            time.sleep(min(int(retry_after), 20) if retry_after.isdigit() else 2 ** attempt)
    raise RuntimeError("unreachable retry state")


def query(**params):
    params.update(action="query", format="json", formatversion=2)
    payload = json.loads(read_url(f"{COMMONS}/w/api.php?{urlencode(params)}", MAX_BYTES))
    if "error" in payload:
        raise ValueError(payload["error"])
    return payload


def category_files(category: str):
    continuation = {}
    while True:
        payload = query(
            list="categorymembers", cmtitle=f"Category:{category}", cmtype="file",
            cmlimit=500, **continuation,
        )
        yield from payload["query"]["categorymembers"]
        continuation = payload.get("continue")
        if not continuation:
            break


def metadata_field(metadata, field):
    return unescape(re.sub(r"<[^>]+>", " ", metadata.get(field, {}).get("value", ""))).strip()


def assess_page(page):
    info = page["imageinfo"][0]
    metadata = info.get("extmetadata", {})
    license_url = metadata_field(metadata, "LicenseUrl")
    author = metadata_field(metadata, "Artist")
    license_name = metadata_field(metadata, "LicenseShortName")
    title = page["title"]
    mime = info.get("mime")
    photo_format = mime in {"image/jpeg", "image/png"}
    public_domain = license_name in {"Public domain", "CC0"}
    reusable = bool(LICENSE.fullmatch(license_url)) or (
        public_domain and (license_name == "Public domain" or bool(LICENSE.fullmatch(license_url)))
    )
    if not photo_format:
        status = "non_photo_format"
    elif min(info["width"], info["height"]) < 224:
        status = "small"
    elif not reusable or (not public_domain and not author):
        status = "license_or_author_unverified"
    else:
        status = "requires_visual_and_provenance_review"
    return {
        "page_id": page["pageid"], "title": title, "source_url": info["descriptionurl"],
        "original_url": info["url"], "author": author, "license": license_name,
        "license_url": license_url, "credit": metadata_field(metadata, "Credit"),
        "description": metadata_field(metadata, "ImageDescription"),
        "width": info["width"], "height": info["height"], "bytes": info["size"],
        "mime": mime, "sha1": info.get("sha1", ""), "status": status,
    }


def image_inventory(ids):
    for start in range(0, len(ids), 50):
        payload = query(
            prop="imageinfo", pageids="|".join(map(str, ids[start:start + 50])),
            iiprop="url|size|mime|sha1|extmetadata",
            iiextmetadatafilter="LicenseUrl|LicenseShortName|Artist|Credit|ImageDescription",
            iiextmetadatalanguage="en",
        )
        for page in payload["query"]["pages"]:
            if page.get("imageinfo"):
                yield assess_page(page)


def catalog_class(categories):
    page_ids = set()
    errors = []
    for category in categories:
        try:
            page_ids.update(item["pageid"] for item in category_files(category))
        except (OSError, ValueError) as exc:
            errors.append(f"{category}: {exc}")
    images = []
    try:
        images.extend(image_inventory(sorted(page_ids)))
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
    return len(page_ids), errors, images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-per-class", type=int, default=0)
    parser.add_argument("--tool-id", action="append", help="Limit this run to specific class IDs")
    args = parser.parse_args()
    if not 0 <= args.samples_per_class <= 20:
        parser.error("--samples-per-class must be between 0 and 20")
    root = Path(__file__).resolve().parents[2]
    taxonomy = json.loads(Path(__file__).with_name("data_taxonomy.json").read_text(encoding="utf-8"))
    output = root / ".data_staging" / "commons"
    output.mkdir(parents=True, exist_ok=True)
    classes = [
        (dataset, tool_id, name_vi, categories)
        for dataset, candidates in taxonomy["candidates"].items()
        for tool_id, (name_vi, _, _, *categories) in candidates.items()
        if not args.tool_id or tool_id in args.tool_id
    ]
    if args.tool_id and {item[1] for item in classes} != set(args.tool_id):
        parser.error("unknown --tool-id")
    suffix = "_selected" if args.tool_id else ""
    inventory_path = output / f"inventory{suffix}.jsonl"
    stats = []
    with inventory_path.open("w", encoding="utf-8") as inventory:
        for dataset, tool_id, name_vi, categories in classes:
            listed, errors, images = catalog_class(categories)
            counts = Counter()
            samples = attempts = 0
            for item in images:
                counts[item["status"]] += 1
                original_url = item["original_url"]
                target = output / "samples" / dataset / tool_id / f"{item['page_id']}.jpg"
                if (
                    (target.is_file() or attempts < args.samples_per_class) and item["mime"] == "image/jpeg"
                    and item["status"] == "requires_visual_and_provenance_review"
                    and item["bytes"] <= MAX_BYTES
                    and urlparse(original_url).hostname == "upload.wikimedia.org"
                ):
                    try:
                        if target.is_file():
                            content = target.read_bytes()
                        else:
                            attempts += 1
                            content = read_url(original_url, MAX_BYTES)
                        if hashlib.sha1(content).hexdigest() != item["sha1"]:
                            raise ValueError("download SHA-1 does not match Commons")
                        if not target.is_file():
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_bytes(content)
                        item["download_path"] = target.relative_to(root).as_posix()
                        samples += 1
                    except (OSError, ValueError) as exc:
                        item["download_error"] = str(exc)
                        counts["download_error"] += 1
                inventory.write(json.dumps(
                    {"dataset": dataset, "tool_id": tool_id, **item}, ensure_ascii=False,
                ) + "\n")
            inventory.flush()
            stats.append({
                "dataset": dataset, "tool_id": tool_id, "name_vi": name_vi,
                "categories": [f"{COMMONS}/wiki/Category:{c.replace(' ', '_')}" for c in categories],
                "listed": listed, "statuses": dict(counts), "downloaded": samples,
                "approved_originals": 0, "errors": errors,
            })
            print(f"{tool_id}: {listed} listed, {samples} downloaded, {len(errors)} errors", flush=True)
    (output / f"summary{suffix}.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8",
    )


if __name__ == "__main__":
    main()
