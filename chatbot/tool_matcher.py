"""Bộ nhận diện tên và bí danh hơn 35 loại dụng cụ cơ khí trong câu hỏi tiếng Việt/Anh."""

from __future__ import annotations

from typing import Dict, List, Tuple

from chatbot.text_normalizer import normalize_text


class ToolMatcher:
    """Khớp tên dụng cụ ưu tiên cụm từ dài nhất trước để tránh trùng lặp từ con."""

    def __init__(self, tools: Dict[str, dict]) -> None:
        pairs: List[Tuple[str, str]] = []
        for tool_id, tool in tools.items():
            raw_names = [tool.get("name", ""), tool.get("name_en", ""), *(tool.get("aliases") or ())]
            for raw in raw_names:
                norm = normalize_text(str(raw))
                if norm and len(norm) >= 2:
                    pairs.append((norm, tool_id))
        # Sắp xếp từ cụm bí danh dài nhất tới ngắn nhất (ví dụ: "búa nhổ đinh" trước "búa" và "đinh")
        pairs.sort(key=lambda item: len(item[0]), reverse=True)
        self._sorted_aliases = pairs

    def find(self, question: str) -> List[str]:
        """Tìm danh sách ``tool_id`` xuất hiện trong câu hỏi (không trùng lắp)."""
        remaining = f" {normalize_text(question)} "
        found: List[str] = []
        for alias, tool_id in self._sorted_aliases:
            token = f" {alias} "
            if token in remaining:
                if tool_id not in found:
                    found.append(tool_id)
                remaining = remaining.replace(token, " ")
        return found
