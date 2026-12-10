"""Bảng ánh xạ tên lớp tiếng Anh (3 bộ dữ liệu) sang tên hiển thị tiếng Việt."""

from __future__ import annotations

from typing import Dict

VIETNAMESE_TOOL_NAMES: Dict[str, str] = {
    "Adjustable Wrench": "Mỏ lết (Cờ lê điều chỉnh)",
    "Allen Key": "Lục giác đơn",
    "Allen Key Set": "Bộ khóa lục giác",
    "Bolt": "Bu lông",
    "Brush": "Cọ / Bàn chải vệ sinh cơ khí",
    "Claw Hammer": "Búa nhổ đinh",
    "Cutting Pliers": "Kìm cắt",
    "Flathead Screwdriver": "Tua vít đầu dẹt",
    "Hand Saw": "Cưa tay",
    "Knife": "Dao kỹ thuật",
    "Nail": "Đinh",
    "Needle-Nose Pliers": "Kìm mỏ nhọn",
    "Non Adjustable Wrench": "Cờ lê cố định",
    "Nut": "Đai ốc (Ê-cu)",
    "PTFE Thread Seal Tape": "Băng tan (Cao su non)",
    "Phillips Screwdriver": "Tua vít đầu chữ thập (Bake)",
    "Regular Pliers": "Kìm bằng (Kìm thường)",
    "Scissors": "Kéo kỹ thuật",
    "Screw": "Vít",
    "Steel Ruler": "Thước thép",
    "Tape Measure": "Thước cuộn",
    "Utility Cutter": "Dao rọc kỹ thuật",
    "Vernier Calipers": "Thước cặp (Thước kẹp du xích)",
    "Voltage Tester": "Bút thử điện",
    "Hammer": "Búa",
    "Wrench": "Cờ lê",
    "Screwdriver": "Tua vít",
    "Screw Driver": "Tua vít",
    "Plier": "Kìm",
    "Pliers": "Kìm",
    "pliers": "Kìm",
    "Rope": "Dây thừng / Dây cáp",
    "Toolbox": "Hộp đựng dụng cụ",
    "Gasoline": "Can nhiên liệu",
    "Gasoline can": "Can nhiên liệu",
    "Gasoline Can": "Can nhiên liệu",
    "Pebble": "Đá cuội / Sỏi",
    "Pebbels": "Đá cuội / Sỏi (lớp nhiễu nền)",
    "Adjustable spanner": "Mỏ lết (Cờ lê điều chỉnh)",
    "Backsaw": "Cưa lưng (Cưa mộng)",
    "Calipers": "Thước cặp (Thước kẹp)",
    "Cutting pliers": "Kìm cắt",
    "Drill": "Máy khoan",
    "Gas wrench": "Cờ lê ống / Cờ lê vặn van gas",
    "Gun": "Súng bắn keo / Súng nhiệt / Súng bắn đinh",
    "Handsaw": "Cưa tay",
    "Needle-nose pliers": "Kìm mỏ nhọn",
    "Ratchet": "Cần siết tự động (Cần lắc)",
    "Tape measure": "Thước cuộn",
    "Utility knife": "Dao rọc kỹ thuật",
}


def get_vietnamese_label(raw_label: str) -> str:
    """Trả về tên tiếng Việt tương ứng hoặc giữ nguyên tên gốc nếu chưa có."""
    normalized = raw_label.strip()
    if normalized in VIETNAMESE_TOOL_NAMES:
        return VIETNAMESE_TOOL_NAMES[normalized]
    lower_map = {k.lower(): v for k, v in VIETNAMESE_TOOL_NAMES.items()}
    return lower_map.get(normalized.lower(), normalized)


def get_vietnamese_folder_name(raw_label: str) -> str:
    """Tạo tên thư mục hợp lệ trên Windows dạng ``Tên tiếng Việt (Tên gốc tiếng Anh)``."""
    raw_clean = raw_label.strip()
    vi_raw = get_vietnamese_label(raw_clean)
    # Làm sạch dấu '/' và dấu ngoặc kép phụ để tên thư mục dễ đọc và hợp lệ trên Windows
    vi_clean = vi_raw.replace(" / ", " - ").replace("/", " - ")
    if "(" in vi_clean and vi_clean.endswith(")"):
        vi_clean = vi_clean.replace("(", "- ").rstrip(")").strip()
    vi_clean = " ".join(vi_clean.split())
    if vi_clean.lower() == raw_clean.lower():
        return raw_clean
    return f"{vi_clean} ({raw_clean})"
