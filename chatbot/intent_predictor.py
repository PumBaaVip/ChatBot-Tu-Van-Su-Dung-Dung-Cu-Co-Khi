"""Bộ dự đoán ý định câu hỏi bằng mô hình Machine Learning (TF-IDF + Logistic Regression)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

import joblib

from chatbot.config import INTENT_MIN_PROBABILITY
from chatbot.text_normalizer import normalize_text

# Chuẩn hóa một số lỗi gõ tiếng Việt phổ biến trước khi phân loại
_TYPO_FIXES = (
    ("sua dung", "su dung"),
    ("su dung dung cu", "su dung"),
    ("nhu the snao", "nhu the nao"),
    ("the snao", "the nao"),
    ("dung nay la gi", "la gi"),
    ("dung cu gi", "la gi"),
    ("san pham gi", "la gi"),
    ("mon gi", "la gi"),
    ("ten gi", "la gi"),
)

_TEMPORAL_USAGE_MODIFIERS = (
    " truoc khi su dung ",
    " sau khi su dung ",
    " trong khi su dung ",
    " trong qua trinh su dung ",
    " khi su dung ",
    " luc su dung ",
)

_EXPLICIT_INTENT_HINTS = (
    ("cong_dung", ("la gi", "ten gi", "san pham gi", "dung cu gi", "cong dung", "tac dung", "chuc nang", "dung de lam gi", "dung vao viec gi")),
    ("cach_chon", ("cach chon", "chon loai", "chon co", "lua chon", "nen chon", "nen mua", "tieu chi chon")),
    ("huong_dan", ("huong dan", "cach dung", "cach su dung", "su dung", "thao tac", "cach cam", "cach do", "cach van", "dung nhu the nao", "dung sao", "lam sao su dung")),
    ("bao_quan", ("bao quan", "bao duong", "ve sinh", "cat giu", "chong ri", "lau chui")),
    ("an_toan", ("an toan", "luu y", "canh bao", "rui ro", "nguy hiem", "ppe", "bao ho", "tranh loi")),
)


def _preprocess_clause(text: str) -> str:
    norm = normalize_text(text)
    for bad, good in _TYPO_FIXES:
        norm = norm.replace(bad, good)
    return norm


def _matches_intent_phrases(padded_clause: str, intent_key: str, phrases: tuple[str, ...]) -> bool:
    check_str = padded_clause
    if intent_key == "huong_dan":
        for mod in _TEMPORAL_USAGE_MODIFIERS:
            check_str = check_str.replace(mod, " ")
    return any(f" {p} " in check_str for p in phrases)


class IntentPredictor:
    """Nạp pipeline đã huấn luyện và dự đoán đơn/đa ý định với ngưỡng xác suất."""

    def __init__(self, pipeline, min_probability: float = INTENT_MIN_PROBABILITY) -> None:
        self.pipeline = pipeline
        self.min_probability = float(min_probability)

    @classmethod
    def load(cls, model_path: Path, min_probability: float = INTENT_MIN_PROBABILITY) -> "IntentPredictor":
        return cls(joblib.load(model_path), min_probability=min_probability)

    def predict(self, question: str) -> Optional[str]:
        """Trả về nhãn ý định có xác suất cao nhất nếu đạt ngưỡng, ngược lại trả ``None``."""
        norm_q = _preprocess_clause(question)
        if not norm_q:
            return None
        probabilities = self.pipeline.predict_proba([norm_q])[0]
        best_index = int(probabilities.argmax())
        if float(probabilities[best_index]) >= self.min_probability:
            return str(self.pipeline.classes_[best_index])

        # Fallback khớp cụm từ rõ ràng nếu người dùng hỏi rất ngắn
        padded = f" {norm_q} "
        for intent_key, phrases in _EXPLICIT_INTENT_HINTS:
            if _matches_intent_phrases(padded, intent_key, phrases):
                return intent_key
        return None

    def predict_multi(self, question: str) -> List[str]:
        """
        Nhận diện một hoặc nhiều ý định trong cùng một câu hỏi ghép
        (ví dụ: "đây là sản phẩm gì và cách sử dụng như thế nào").
        """
        raw = (question or "").strip()
        if not raw:
            return []

        found: List[str] = []
        clauses = [c.strip() for c in re.split(r"(?:\bvà\b|,|;|\brồi\b|\bcũng như\b)", raw, flags=re.IGNORECASE) if c.strip()]
        if not clauses:
            clauses = [raw]

        for clause in clauses:
            norm_c = _preprocess_clause(clause)
            if not norm_c:
                continue
            padded = f" {norm_c} "

            # 1. Kiểm tra dấu hiệu hỏi tên/sản phẩm gì hoặc từ khóa ý định tường minh
            matched_explicit = False
            for intent_key, phrases in _EXPLICIT_INTENT_HINTS:
                if _matches_intent_phrases(padded, intent_key, phrases):
                    if intent_key not in found:
                        found.append(intent_key)
                    matched_explicit = True

            # 2. Chạy ML classifier trên mệnh đề khi chưa khớp từ khóa ý định tường minh
            if not matched_explicit:
                probs = self.pipeline.predict_proba([norm_c])[0]
                best_idx = int(probs.argmax())
                if float(probs[best_idx]) >= self.min_probability:
                    ml_intent = str(self.pipeline.classes_[best_idx])
                    if ml_intent not in found:
                        found.append(ml_intent)

        if not found:
            single = self.predict(raw)
            if single:
                found.append(single)
        return found

    def predict_with_score(self, question: str) -> tuple[Optional[str], float]:
        norm_q = _preprocess_clause(question)
        probabilities = self.pipeline.predict_proba([norm_q])[0]
        best_index = int(probabilities.argmax())
        best_prob = float(probabilities[best_index])
        if best_prob < self.min_probability:
            return None, best_prob
        return str(self.pipeline.classes_[best_index]), best_prob
