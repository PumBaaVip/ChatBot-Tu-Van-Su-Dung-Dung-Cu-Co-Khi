"""Cấu hình trung tâm cho hệ thống MECH AI (Pure ML: Vision CNN + NLP Intent ML + SQLite)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
MODELS_DIR: Path = ROOT_DIR / "models"
INTENT_MODEL_PATH: Path = MODELS_DIR / "intent_pipeline.joblib"
DATABASE_DIR: Path = ROOT_DIR / "database"
DB_PATH: Path = DATABASE_DIR / "mech_ai.db"
UPLOADS_DIR: Path = DATABASE_DIR / "chat_uploads"
RESULTS_DIR: Path = ROOT_DIR / "results"
LOGS_DIR: Path = RESULTS_DIR / "logs"

DATASET_NAMES: Tuple[str, ...] = ("dataset_1", "dataset_2", "dataset_3")
SUPPORTED_ARCHITECTURES: Tuple[str, ...] = (
    "resnet50",
    "mobilenet_v2",
    "efficientnet_b0",
    "densenet121",
    "vgg16",
)

IMAGE_SIZE: Tuple[int, int] = (224, 224)
MIN_IMAGE_DIMENSION: int = 32
MAX_UPLOAD_SIZE_MB: int = 10
ALLOWED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

CONFIDENCE_THRESHOLD: float = 0.80
TOP_K: int = 3
INTENT_MIN_PROBABILITY: float = 0.34


def setup_logging(log_filename: str = "mech_ai.log", log_level: int = logging.INFO) -> logging.Logger:
    """Khởi tạo logger chung lưu trong results/logs/."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("mech_ai")
    if logger.handlers:
        return logger
    logger.setLevel(log_level)
    formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    file_handler = logging.FileHandler(LOGS_DIR / log_filename, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger
