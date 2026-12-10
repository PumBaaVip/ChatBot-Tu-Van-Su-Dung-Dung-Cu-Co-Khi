"""Đọc và kiểm định dữ liệu huấn luyện phân loại ý định (data/intents.csv)."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import List, Tuple


def load_dataset(csv_path: Path) -> Tuple[List[str], List[str]]:
    """Đọc cột ``text,intent`` từ tệp CSV và kiểm tra tính hợp lệ."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu ý định: {path}")

    questions: List[str] = []
    labels: List[str] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "text" not in reader.fieldnames or "intent" not in reader.fieldnames:
            raise ValueError(f"Tệp {path} phải có 2 cột 'text' và 'intent'.")
        for idx, row in enumerate(reader, start=2):
            text = (row.get("text") or "").strip()
            intent = (row.get("intent") or "").strip()
            if not text or not intent:
                raise ValueError(f"Dòng {idx} trong {path} thiếu text hoặc intent.")
            questions.append(text)
            labels.append(intent)

    if len(set(labels)) < 2:
        raise ValueError("Cần ít nhất 2 nhóm ý định để huấn luyện bộ phân loại.")
    counts = Counter(labels)
    if min(counts.values()) < 4:
        raise ValueError(f"Mỗi nhãn ý định cần tối thiểu 4 mẫu huấn luyện: {dict(counts)}")
    return questions, labels
