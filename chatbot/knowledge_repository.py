"""Kho tri thức dụng cụ cơ khí chuẩn hóa đọc trực tiếp từ data/tools.json và data/answers.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class Answer:
    """Câu trả lời chuẩn kèm nguồn tham khảo chính thức."""

    text: str
    source: str
    ref_label: str = ""


class KnowledgeRepository:
    """Quản lý hơn 35 loại dụng cụ cơ khí và câu trả lời theo từng nhóm ý định."""

    def __init__(self, tools: Dict[str, Any], answers: Dict[str, Any]) -> None:
        self.tools = tools
        self.answers = answers
        self._label_to_tool_id: Dict[str, str] = {}
        for tool_id, info in tools.items():
            for key_name in [info.get("name", ""), info.get("name_en", ""), *(info.get("dataset_labels") or ()), *(info.get("aliases") or ())]:
                norm = str(key_name).strip().lower()
                if norm and norm not in self._label_to_tool_id:
                    self._label_to_tool_id[norm] = tool_id

    @classmethod
    def load(cls, tools_path: Path, answers_path: Path) -> "KnowledgeRepository":
        tools = json.loads(Path(tools_path).read_text(encoding="utf-8"))
        answers = json.loads(Path(answers_path).read_text(encoding="utf-8"))
        return cls(tools, answers)

    def find_answer(self, tool_id: str, intent: str) -> Optional[Answer]:
        entry = self.answers.get(tool_id, {}).get(intent)
        if not entry:
            return None
        return Answer(
            text=str(entry.get("text", "")),
            source=str(entry.get("source", "")),
            ref_label=str(entry.get("ref_label", "")),
        )

    def resolve_tool_id_from_label(self, predicted_label: str) -> Optional[str]:
        return self._label_to_tool_id.get(predicted_label.strip().lower())

    def get_tool_overview(self, tool_id: str) -> Dict[str, Any]:
        """Tổng hợp đầy đủ thông tin công dụng, cách sử dụng, bảo quản và an toàn."""
        tool_info = self.tools.get(tool_id, {})
        tool_ans = self.answers.get(tool_id, {})
        sections: List[str] = []
        source_url = ""
        ref_label = ""
        ordered = [
            ("cong_dung", "Công dụng"),
            ("cach_chon", "Cách chọn"),
            ("huong_dan", "Hướng dẫn sử dụng"),
            ("bao_quan", "Bảo quản"),
            ("an_toan", "An toàn lao động & PPE"),
        ]
        for intent_key, heading in ordered:
            entry = tool_ans.get(intent_key)
            if entry and entry.get("text"):
                sections.append(f"- **{heading}:** {entry['text']}")
                if not source_url and entry.get("source"):
                    source_url = str(entry["source"])
                if not ref_label and entry.get("ref_label"):
                    ref_label = str(entry["ref_label"])
        return {
            "tool_id": tool_id,
            "name": tool_info.get("name", tool_id),
            "name_en": tool_info.get("name_en", ""),
            "markdown": "\n".join(sections),
            "source": source_url,
            "ref_label": ref_label,
        }
