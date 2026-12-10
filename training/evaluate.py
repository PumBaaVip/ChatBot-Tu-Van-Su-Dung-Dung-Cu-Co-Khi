"""Đánh giá mô hình phân loại ý định trên tập kiểm tra."""

from __future__ import annotations

from typing import Sequence

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def print_evaluation(y_true: Sequence[str], y_pred: Sequence[str]) -> dict:
    """In báo cáo phân loại, Macro-F1 và ma trận nhầm lẫn."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    report = classification_report(y_true, y_pred, digits=4)
    cm = confusion_matrix(y_true, y_pred)
    print(f"Test Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f}")
    print(report)
    print("Confusion Matrix:\n", cm)
    return {"accuracy": acc, "macro_f1": macro_f1, "confusion_matrix": cm.tolist()}
