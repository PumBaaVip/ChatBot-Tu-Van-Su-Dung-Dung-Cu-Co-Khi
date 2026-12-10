"""Tiện ích xác định thiết bị chạy PyTorch (CPU / CUDA GPU)."""

from __future__ import annotations

import torch


def resolve_device(preferred: str = "auto") -> torch.device:
    pref = preferred.strip().lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Yêu cầu CUDA nhưng máy không có GPU hỗ trợ.")
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Thiết bị không hợp lệ: {preferred}. Dùng 'auto', 'cuda' hoặc 'cpu'.")
