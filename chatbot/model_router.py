"""
Model Router tự động cho MECH AI (3 Dataset × 5 Kiến trúc = 15 checkpoint thật).

Nguyên tắc thiết kế:
1. Chỉ sử dụng các checkpoint đã huấn luyện thực tế trong `models/` (không huấn luyện lại, không xóa).
2. Không sử dụng mô hình phân loại ảnh cho câu hỏi văn bản thuần túy.
3. Sử dụng đúng `class_mapping.json` riêng biệt cho từng dataset.
4. Ưu tiên mô hình có kết quả Validation cao nhất, checkpoint hợp lệ và khớp nhóm dụng cụ.
5. Thông báo rõ nếu độ tin cậy thấp (< ngưỡng) hoặc không xác định được dụng cụ chắc chắn.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from chatbot.config import (
    CONFIDENCE_THRESHOLD,
    DATASET_NAMES,
    MODELS_DIR,
    SUPPORTED_ARCHITECTURES,
    setup_logging,
)
from chatbot.database import MechAIDatabase
from chatbot.vision_predictor import ImageInput, PredictionResult, ToolPredictor

LOGGER = setup_logging(log_filename="prediction.log")

DATASET_DISPLAY_NAMES: Dict[str, str] = {
    "dataset_1": "Bộ dữ liệu 1 — Dụng cụ cơ khí & phần cứng (24 loại)",
    "dataset_2": "Bộ dữ liệu 2 — Dụng cụ thi công cỡ nhỏ (8 loại)",
    "dataset_3": "Bộ dữ liệu 3 — Dụng cụ công nghiệp & an toàn (16 loại)",
}

# Từ khóa gợi ý nhóm dataset theo đặc trưng lớp riêng của từng dataset
_DATASET_SPECIFIC_HINTS: Dict[str, Tuple[str, ...]] = {
    "dataset_3": (
        "máy khoan",
        "khoan cầm tay",
        "drill",
        "tay vặn cóc",
        "cần siết tự động",
        "cần lắc",
        "ratchet",
        "cưa lưng",
        "cưa mộng",
        "backsaw",
        "cờ lê ống",
        "van gas",
        "gas wrench",
        "súng bắn",
        "gun",
    ),
    "dataset_2": (
        "hộp dụng cụ",
        "hộp đồ nghề",
        "toolbox",
        "can xăng",
        "can nhiên liệu",
        "gasoline can",
        "dây thừng",
        "dây cáp",
        "rope",
        "đá cuội",
        "sỏi",
        "pebbels",
    ),
    "dataset_1": (
        "mỏ lết",
        "adjustable wrench",
        "lục giác",
        "allen key",
        "bu lông",
        "bu-lông",
        "bolt",
        "đai ốc",
        "ê-cu",
        "nut",
        "đinh",
        "nail",
        "băng tan",
        "cao su non",
        "ptfe",
        "thước cặp",
        "vernier calipers",
        "thước thép",
        "steel ruler",
        "bút thử điện",
        "voltage tester",
        "kéo kỹ thuật",
        "scissors",
        "chổi",
        "bàn chải",
        "brush",
        "búa nhổ đinh",
        "claw hammer",
    ),
}


@dataclass(frozen=True)
class ModelCandidateInfo:
    """Thông tin checkpoint thực tế được phát hiện trong thư mục `models/`."""

    dataset_name: str
    architecture: str
    checkpoint_path: Path
    class_mapping_path: Path
    best_val_accuracy: float
    test_accuracy: float
    f1_macro: float
    inference_ms_per_image: float
    num_classes: int
    valid: bool = True


@dataclass
class ModelRouteDecision:
    """Kết quả định tuyến mô hình và nhận diện (nếu có ảnh)."""

    route_type: str  # "text_intent_ml" | "vision_intent_ml"
    selected_dataset: Optional[str]
    selected_architecture: Optional[str]
    reason: str
    prediction: Optional[PredictionResult] = None
    candidate_predictions: List[PredictionResult] = field(default_factory=list)
    used_vision: bool = False


class ModelRouter:
    """Bộ định tuyến thông minh giữa phân loại ý định ML văn bản và 15 mô hình thị giác CNN."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        db: Optional[MechAIDatabase] = None,
        predictor: Optional[ToolPredictor] = None,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
        self.db = db
        self.predictor = predictor or ToolPredictor(
            models_dir=self.models_dir,
            default_confidence_threshold=confidence_threshold,
        )
        self.confidence_threshold = float(confidence_threshold)
        self._catalog: Optional[Dict[str, List[ModelCandidateInfo]]] = None

    def discover_valid_models(self, refresh: bool = False) -> Dict[str, List[ModelCandidateInfo]]:
        """Quét 15 checkpoint thật trong `models/` và xếp hạng theo Validation Accuracy."""
        if self._catalog is not None and not refresh:
            return self._catalog

        db_metrics: Dict[Tuple[str, str], Dict[str, Any]] = {}
        if self.db is not None:
            for row in self.db.list_model_experiments():
                db_metrics[(str(row["dataset_name"]), str(row["architecture"]))] = row

        catalog: Dict[str, List[ModelCandidateInfo]] = {}
        for dataset_name in DATASET_NAMES:
            dataset_dir = self.models_dir / dataset_name
            root_mapping = dataset_dir / "class_mapping.json"
            candidates: List[ModelCandidateInfo] = []

            for arch in SUPPORTED_ARCHITECTURES:
                arch_dir = dataset_dir / arch
                ckpt_path = arch_dir / "best_model.pt"
                mapping_path = (
                    arch_dir / "class_mapping.json"
                    if (arch_dir / "class_mapping.json").exists()
                    else root_mapping
                )
                if not ckpt_path.exists() or not mapping_path.exists():
                    continue

                info_path = arch_dir / "model_info.json"
                info_json: Dict[str, Any] = {}
                if info_path.exists():
                    try:
                        info_json = json.loads(info_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        info_json = {}

                db_row = db_metrics.get((dataset_name, arch), {})
                val_acc = float(
                    db_row.get("best_val_accuracy")
                    or info_json.get("best_val_accuracy")
                    or 0.0
                )
                test_acc = float(db_row.get("test_accuracy") or 0.0)
                f1_macro = float(db_row.get("f1_macro") or 0.0)
                infer_ms = float(db_row.get("inference_ms_per_image") or 999.0)
                num_classes = int(
                    db_row.get("num_classes") or info_json.get("num_classes") or 0
                )

                candidates.append(
                    ModelCandidateInfo(
                        dataset_name=dataset_name,
                        architecture=arch,
                        checkpoint_path=ckpt_path,
                        class_mapping_path=mapping_path,
                        best_val_accuracy=val_acc,
                        test_accuracy=test_acc,
                        f1_macro=f1_macro,
                        inference_ms_per_image=infer_ms,
                        num_classes=num_classes,
                        valid=True,
                    )
                )

            # Ưu tiên Best Validation Accuracy cao nhất, sau đó F1-Macro và tốc độ suy luận
            candidates.sort(
                key=lambda c: (-c.best_val_accuracy, -c.f1_macro, c.inference_ms_per_image)
            )
            if candidates:
                catalog[dataset_name] = candidates

        self._catalog = catalog
        return catalog

    def get_best_model_for_dataset(self, dataset_name: str) -> Optional[ModelCandidateInfo]:
        catalog = self.discover_valid_models()
        items = catalog.get(dataset_name, [])
        return items[0] if items else None

    @staticmethod
    def _infer_dataset_hints_from_text(question: str) -> List[str]:
        lowered = re.sub(r"\s+", " ", (question or "").strip().lower())
        if not lowered:
            return []
        matched: List[str] = []
        for ds_name in ("dataset_3", "dataset_2", "dataset_1"):
            hints = _DATASET_SPECIFIC_HINTS.get(ds_name, ())
            if any(h in lowered for h in hints):
                matched.append(ds_name)
        return matched

    @staticmethod
    def _score_prediction_candidate(
        pred: PredictionResult,
        model_info: ModelCandidateInfo,
        hinted_datasets: List[str],
    ) -> float:
        top1 = float(pred.confidence)
        top2 = float(pred.top_predictions[1].confidence) if len(pred.top_predictions) > 1 else 0.0
        margin = max(0.0, top1 - top2)
        # Chỉ dùng best_val_accuracy làm tie-breaker rất nhỏ để tránh bộ nhiều lớp (dataset_1/3)
        # chèn ép bộ ít lớp hơn (như Gasoline Can / Toolbox ở dataset_2) khi độ tin cậy tương đương.
        val_bonus = 0.005 * model_info.best_val_accuracy
        hint_bonus = 0.12 if pred.dataset_name in hinted_datasets else 0.0
        non_tool_penalty = -0.18 if pred.predicted_label.strip().lower() == "pebbels" else 0.0
        return (0.75 * top1) + (0.25 * margin) + val_bonus + hint_bonus + non_tool_penalty

    def _refine_close_tie_with_second_model(
        self,
        scored_candidates: List[Tuple[float, PredictionResult, ModelCandidateInfo]],
        catalog: Dict[str, List[ModelCandidateInfo]],
        image_source: ImageInput,
        filename: Optional[str],
        threshold: float,
    ) -> List[Tuple[float, PredictionResult, ModelCandidateInfo]]:
        """Khi 2 bộ dữ liệu dẫn đầu có điểm sát nhau (< 0.04), kiểm tra chéo bằng kiến trúc đứng thứ 2 để lọc ảo giác ngoài phân phối."""
        if len(scored_candidates) < 2:
            return scored_candidates
        first_score, _, _ = scored_candidates[0]
        second_score, _, _ = scored_candidates[1]
        if (first_score - second_score) >= 0.04:
            return scored_candidates

        refined: List[Tuple[float, PredictionResult, ModelCandidateInfo]] = []
        for idx, (base_score, pred1, info1) in enumerate(scored_candidates):
            if idx < 2 and len(catalog.get(info1.dataset_name, [])) >= 2:
                info2 = catalog[info1.dataset_name][1]
                pred2 = self.predictor.predict(
                    image_source=image_source,
                    dataset_name=info2.dataset_name,
                    architecture=info2.architecture,
                    filename=filename,
                    confidence_threshold=threshold,
                    class_mapping_path=info2.class_mapping_path,
                )
                if pred2.predicted_label == pred1.predicted_label:
                    consensus_score = 0.55 * base_score + 0.45 * float(pred2.confidence)
                else:
                    # Kiến trúc thứ 2 không đồng thuận nhãn -> dấu hiệu ảnh ngoài phân phối của dataset này
                    consensus_score = 0.55 * base_score
                refined.append((consensus_score, pred1, info1))
            else:
                refined.append((base_score, pred1, info1))

        refined.sort(key=lambda item: item[0], reverse=True)
        return refined

    def route(
        self,
        question: str = "",
        image_source: Optional[ImageInput] = None,
        filename: Optional[str] = None,
        preferred_dataset: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
    ) -> ModelRouteDecision:
        """
        Định tuyến tự động:
        - Không có ảnh -> tuyệt đối không gọi CNN (`route_type='text_intent_ml'`).
        - Có ảnh -> đánh giá bằng mô hình có Validation Accuracy cao nhất phù hợp với nhóm dữ liệu.
        """
        if image_source is None:
            return ModelRouteDecision(
                route_type="text_intent_ml",
                selected_dataset=None,
                selected_architecture=None,
                reason="Câu hỏi văn bản thuần túy: định tuyến sang bộ phân loại ý định ML & kho tri thức (không dùng mô hình phân loại ảnh).",
                used_vision=False,
            )

        catalog = self.discover_valid_models()
        if not catalog:
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint mô hình hợp lệ trong {self.models_dir}."
            )

        threshold = (
            self.confidence_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        hinted_datasets = self._infer_dataset_hints_from_text(question)

        if preferred_dataset and preferred_dataset in catalog:
            best_info = catalog[preferred_dataset][0]
            pred = self.predictor.predict(
                image_source=image_source,
                dataset_name=best_info.dataset_name,
                architecture=best_info.architecture,
                filename=filename,
                confidence_threshold=threshold,
                class_mapping_path=best_info.class_mapping_path,
            )
            return ModelRouteDecision(
                route_type="vision_intent_ml",
                selected_dataset=best_info.dataset_name,
                selected_architecture=best_info.architecture,
                reason=(
                    f"Chọn {DATASET_DISPLAY_NAMES.get(best_info.dataset_name, best_info.dataset_name)} "
                    f"với kiến trúc `{best_info.architecture}` (Validation Acc: {best_info.best_val_accuracy * 100:.2f}%)."
                ),
                prediction=pred,
                candidate_predictions=[pred],
                used_vision=True,
            )

        # Thứ tự ưu tiên khảo sát: nhóm có từ khóa gợi ý trước, còn lại kiểm tra cả 3 dataset
        candidate_datasets: List[str] = []
        for ds in hinted_datasets + ["dataset_1", "dataset_3", "dataset_2"]:
            if ds in catalog and ds not in candidate_datasets:
                candidate_datasets.append(ds)

        scored_candidates: List[Tuple[float, PredictionResult, ModelCandidateInfo]] = []
        for ds_name in candidate_datasets:
            model_info = catalog[ds_name][0]
            pred = self.predictor.predict(
                image_source=image_source,
                dataset_name=model_info.dataset_name,
                architecture=model_info.architecture,
                filename=filename,
                confidence_threshold=threshold,
                class_mapping_path=model_info.class_mapping_path,
            )
            score = self._score_prediction_candidate(pred, model_info, hinted_datasets)
            scored_candidates.append((score, pred, model_info))

        scored_candidates.sort(key=lambda item: item[0], reverse=True)
        if not hinted_datasets:
            scored_candidates = self._refine_close_tie_with_second_model(
                scored_candidates=scored_candidates,
                catalog=catalog,
                image_source=image_source,
                filename=filename,
                threshold=threshold,
            )
        _, winner_pred, winner_info = scored_candidates[0]
        all_preds = [item[1] for item in scored_candidates]

        ds_label = DATASET_DISPLAY_NAMES.get(winner_info.dataset_name, winner_info.dataset_name)
        if winner_pred.is_uncertain:
            reason = (
                f"Định tuyến qua {ds_label} / `{winner_info.architecture}` "
                f"(Val Acc: {winner_info.best_val_accuracy * 100:.2f}%), nhưng độ tin cậy "
                f"{winner_pred.confidence * 100:.1f}% < ngưỡng {threshold * 100:.0f}%."
            )
        else:
            reason = (
                f"Tự động chọn {ds_label} với `{winner_info.architecture}` "
                f"(Val Acc: {winner_info.best_val_accuracy * 100:.2f}%, "
                f"độ tin cậy nhận diện: {winner_pred.confidence * 100:.1f}%)."
            )

        LOGGER.info(
            "ModelRouter selected %s/%s (label=%s, conf=%.4f, uncertain=%s)",
            winner_info.dataset_name,
            winner_info.architecture,
            winner_pred.predicted_label,
            winner_pred.confidence,
            winner_pred.is_uncertain,
        )
        return ModelRouteDecision(
            route_type="vision_intent_ml",
            selected_dataset=winner_info.dataset_name,
            selected_architecture=winner_info.architecture,
            reason=reason,
            prediction=winner_pred,
            candidate_predictions=all_preds,
            used_vision=True,
        )
