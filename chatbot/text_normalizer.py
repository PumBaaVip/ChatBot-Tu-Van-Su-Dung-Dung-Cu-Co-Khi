"""Chuẩn hóa văn bản tiếng Việt phục vụ nhận diện dụng cụ và phân loại ý định ML."""

from __future__ import annotations

import re
import unicodedata


def normalize_text(text: str) -> str:
    """Chuyển chữ thường, bỏ dấu tiếng Việt, bỏ dấu câu và chuẩn hóa khoảng trắng."""
    folded = unicodedata.normalize("NFD", (text or "").casefold()).replace("đ", "d")
    unaccented = "".join(char for char in folded if not unicodedata.combining(char))
    return " ".join(re.findall(r"\w+", unaccented))
