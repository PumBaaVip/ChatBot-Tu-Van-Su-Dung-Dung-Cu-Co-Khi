"""Inventory or sample the public OORT ZIP through bounded HTTP byte ranges."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from io import RawIOBase
from pathlib import PurePosixPath
import re
from urllib.request import Request, urlopen
from zipfile import ZipFile

from training.vision.audit_data import STAGING, load_json, write_json


REVISION = "49af71331d9c5ec3fcbf171b801bb2c180616b7c"
SOURCE = f"https://huggingface.co/datasets/OORTDataHub/Diverse-Tools/tree/{REVISION}"
URL = f"https://huggingface.co/datasets/OORTDataHub/Diverse-Tools/resolve/{REVISION}/archive-2.zip"
MAX_RANGE = 24 * 1024**2
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


class RemoteZip(RawIOBase):
    def __init__(self, url):
        self.url = url
        self.position = 0
        self.offset = 0
        self.buffer = b""
        self.total = None
        self.fetch(0, 1)

    def fetch(self, start, size):
        if size < 1 or size > MAX_RANGE:
            raise ValueError(f"Unexpected range length: {size}")
        end = start + size - 1
        request = Request(self.url, headers={
            "Range": f"bytes={start}-{end}", "User-Agent": "MECH-AI-Data-Audit/1.0",
        })
        with urlopen(request, timeout=35) as response:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if response.status != 206 or not match:
                raise OSError("Origin did not honor a bounded range request")
            first, last, size_total = map(int, match.groups())
            if first != start or last != end or (self.total is not None and self.total != size_total):
                raise OSError("Server returned a different byte range")
            content = response.read(size + 1)
        if len(content) != size:
            raise OSError("Truncated response")
        self.total, self.offset, self.buffer = size_total, start, content

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        base = (0, self.position, self.total)[whence]
        if base + offset < 0:
            raise OSError("Negative seek")
        self.position = base + offset
        return self.position

    def read(self, size=-1):
        available = max(0, self.total - self.position)
        length = available if size < 0 else min(available, size)
        if not length:
            return b""
        end = self.position + length
        if self.position < self.offset or end > self.offset + len(self.buffer):
            self.fetch(self.position, length)
        start = self.position - self.offset
        self.position = end
        return self.buffer[start:start + length]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pick", type=str, nargs=2, action="append", metavar=("LABEL", "MEMBER_PREFIX"))
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--more", action="store_true", help="Append a new, deterministic sample without replacing earlier entries")
    args = parser.parse_args()
    if not 1 <= args.limit <= 300:
        parser.error("--limit must be in 1..300")
    output = STAGING / "dataset3_priority" / "sources" / "oort"
    output.mkdir(parents=True, exist_ok=True)
    reader = RemoteZip(URL)
    with ZipFile(reader) as archive:
        entries = [member for member in archive.infolist() if member.filename.startswith("archive-2/")
                   and PurePosixPath(member.filename).suffix.lower() in PHOTO_SUFFIXES and not member.is_dir()]
        with (output / "members.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("member", "bytes"))
            writer.writerows((member.filename, member.file_size) for member in entries)
        counts = Counter(member.filename.split("/")[1] for member in entries)
        write_json(output / "archive_summary.json", {"source": SOURCE, "archive_url": URL,
                   "archive_bytes": reader.total, "license": "Apache-2.0", "image_members_per_collection": counts})
        print(f"{len(entries)} image members; top folders: {counts.most_common(35)}", flush=True)
        for label, prefix in args.pick or []:
            matches = [m for m in entries if m.filename.startswith(prefix) and 0 < m.file_size <= 12 * 1024**2]
            if not matches:
                print(f"No match {label}: {prefix}", flush=True)
                continue
            folder = output / label
            folder.mkdir(exist_ok=True)
            result_path = output / f"{label}_samples.json"
            results = load_json(result_path) if args.more and result_path.exists() else []
            if args.more:
                already = {result["member"] for result in results}
                chosen = sorted((m for m in matches if m.filename not in already),
                                key=lambda m: hashlib.sha256(m.filename.encode()).hexdigest())[:args.limit]
            else:
                chosen = [matches[(i * len(matches)) // min(args.limit, len(matches))]
                          for i in range(min(args.limit, len(matches)))]
            for member in chosen:
                name = hashlib.sha256(member.filename.encode("utf-8")).hexdigest()[:20]
                target = folder / f"{name}{PurePosixPath(member.filename).suffix.lower()}"
                try:
                    if not target.is_file():
                        reader.fetch(member.header_offset, min(member.compress_size + 1024, reader.total - member.header_offset))
                        target.write_bytes(archive.read(member))
                    results.append({"label": label, "member": member.filename,
                                    "path": target.relative_to(STAGING).as_posix(), "source": SOURCE,
                                    "archive_url": URL, "license": "Apache-2.0"})
                except (OSError, ValueError) as exc:
                    print(f"{label}/{name}: {exc}", flush=True)
            write_json(result_path, results)
            print(f"{label}: {len(results)} photos downloaded", flush=True)


if __name__ == "__main__":
    main()
