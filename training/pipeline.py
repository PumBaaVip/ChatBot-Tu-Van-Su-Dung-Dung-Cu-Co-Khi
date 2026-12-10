"""Xây dựng pipeline TF-IDF kết hợp Logistic Regression cho phân loại ý định tiếng Việt."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from chatbot.text_normalizer import normalize_text


def build_pipeline() -> Pipeline:
    """Tạo pipeline TF-IDF (n-gram ký tự 2–5 sau chuẩn hóa dấu) + Logistic Regression."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=normalize_text,
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    sublinear_tf=True,
                ),
            ),
            ("classifier", LogisticRegression(C=8.0, max_iter=1000)),
        ]
    )
