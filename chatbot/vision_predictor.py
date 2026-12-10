"""
Bộ suy luận nhận diện hình ảnh dụng cụ cơ khí bằng PyTorch (15 checkpoint trên 3 bộ dữ liệu).

Đảm bảo tách biệt tuyệt đối: mỗi mô hình CHỈ nạp `class_mapping.json` tương ứng với
dataset mà nó đã được huấn luyện.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from chatbot.config import (
    ALLOWED_IMAGE_EXTENSIONS,
    CONFIDENCE_THRESHOLD,
    DATASET_NAMES,
    MAX_UPLOAD_SIZE_MB,
    MIN_IMAGE_DIMENSION,
    MODELS_DIR,
    SUPPORTED_ARCHITECTURES,
    TOP_K,
    setup_logging,
)
from training.vision.cnn_models import build_model
from training.vision.labels_vi import get_vietnamese_label
from training.vision.trainer_utils import resolve_device
from training.vision.transforms import build_eval_transforms

LOGGER = setup_logging(log_filename="prediction.log")

ImageInput = Union[Path, str, bytes, BinaryIO, Image.Image]


@dataclass(frozen=True)
class PredictionCandidate:
    rank: int
    class_id: int
    label: str
    label_vi: str
    confidence: float
    confidence_percent: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PredictionResult:
    dataset_name: str
    architecture: str
    image_filename: str
    image_path: str
    image_sha256: str
    predicted_label: str
    predicted_label_vi: str
    confidence: float
    is_uncertain: bool
    confidence_threshold: float
    uncertainty_message: str
    top_predictions: List[PredictionCandidate]
    inference_time_ms: float
    checkpoint_path: str

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["top_predictions"] = [c.to_dict() for c in self.top_predictions]
        return payload


@dataclass
class _LoadedModelBundle:
    dataset_name: str
    architecture: str
    model: torch.nn.Module
    transform: Any
    class_to_id: Dict[str, int]
    id_to_class: Dict[int, str]
    vietnamese_names: Dict[str, str]
    checkpoint_path: Path
    device: torch.device


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _validate_class_mapping_dict(
    mapping: Dict[str, Any],
    expected_dataset: str,
    source_label: str,
) -> Tuple[Dict[str, int], Dict[int, str], Dict[str, str]]:
    mapped_dataset = str(mapping.get("dataset_name", "")).strip()
    if mapped_dataset and mapped_dataset != expected_dataset:
        raise ValueError(
            f"Strict class mapping violation: {source_label} thuộc '{mapped_dataset}', "
            f"không thể dùng cho mô hình huấn luyện trên '{expected_dataset}'."
        )

    if "class_to_id" not in mapping or "num_classes" not in mapping:
        raise ValueError(f"Định dạng class_mapping không hợp lệ tại {source_label}.")

    num_classes = int(mapping["num_classes"])
    class_to_id = {str(k): int(v) for k, v in mapping["class_to_id"].items()}
    if len(class_to_id) != num_classes:
        raise ValueError(
            f"Sai lệch số lớp trong {source_label}: len(class_to_id)={len(class_to_id)} != num_classes={num_classes}."
        )

    raw_id_to_class = mapping.get("id_to_class")
    if raw_id_to_class is not None:
        id_to_class = {int(k): str(v) for k, v in raw_id_to_class.items()}
    else:
        id_to_class = {idx: cls_name for cls_name, idx in class_to_id.items()}

    expected_ids = set(range(num_classes))
    if set(id_to_class.keys()) != expected_ids or set(class_to_id.values()) != expected_ids:
        raise ValueError(f"ID lớp không liên tục trong {source_label}.")

    for cls_name, idx in class_to_id.items():
        if id_to_class.get(idx) != cls_name:
            raise ValueError(f"Không khớp class_to_id / id_to_class tại id={idx}.")

    vietnamese_names = {str(k): str(v) for k, v in (mapping.get("vietnamese_names") or {}).items()}
    return class_to_id, id_to_class, vietnamese_names


def _extract_classifier_out_features(model: torch.nn.Module, architecture: str) -> int:
    arch = architecture.lower().strip()
    head = model.fc if arch == "resnet50" else model.classifier
    if isinstance(head, torch.nn.Linear):
        return int(head.out_features)
    for layer in reversed(list(head.modules())):
        if isinstance(layer, torch.nn.Linear):
            return int(layer.out_features)
    raise ValueError(f"Không xác định được số lớp đầu ra cho kiến trúc {architecture}.")


def validate_and_load_image(
    image_source: ImageInput,
    filename: Optional[str] = None,
    max_upload_size_mb: int = MAX_UPLOAD_SIZE_MB,
    min_dimension: int = MIN_IMAGE_DIMENSION,
    allowed_extensions: Tuple[str, ...] = ALLOWED_IMAGE_EXTENSIONS,
) -> Tuple[Image.Image, str, str, str]:
    max_bytes = int(max_upload_size_mb) * 1024 * 1024
    path_str = ""

    if isinstance(image_source, Image.Image):
        img_name = filename or "uploaded_image.png"
        buf = io.BytesIO()
        image_source.convert("RGB").save(buf, format="PNG")
        raw_bytes = buf.getvalue()
        if len(raw_bytes) > max_bytes:
            raise ValueError(f"Ảnh vượt quá kích thước tối đa {max_upload_size_mb} MB.")
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        rgb_img = ImageOps.exif_transpose(image_source).convert("RGB")
    else:
        if isinstance(image_source, (str, Path)):
            path = Path(image_source)
            if not path.exists() or not path.is_file():
                raise FileNotFoundError(f"Không tìm thấy tệp ảnh: {path}")
            ext = path.suffix.lower()
            if ext not in allowed_extensions:
                raise ValueError(f"Định dạng ảnh '{ext}' không hợp lệ. Hỗ trợ: {', '.join(allowed_extensions)}")
            raw_bytes = path.read_bytes()
            img_name = filename or path.name
            path_str = str(path)
        elif isinstance(image_source, (bytes, bytearray)):
            raw_bytes = bytes(image_source)
            img_name = filename or "uploaded_image.jpg"
        elif hasattr(image_source, "read"):
            raw_name = getattr(image_source, "name", "") or ""
            img_name = filename or Path(raw_name).name or "uploaded_image.jpg"
            if img_name and "." in img_name:
                ext = Path(img_name).suffix.lower()
                if ext not in allowed_extensions:
                    raise ValueError(f"Định dạng ảnh '{ext}' không hợp lệ. Hỗ trợ: {', '.join(allowed_extensions)}")
            if hasattr(image_source, "seek"):
                image_source.seek(0)
            raw_bytes = image_source.read()
        else:
            raise TypeError(f"Unsupported image input type: {type(image_source)!r}")

        if not raw_bytes:
            raise ValueError("Tệp ảnh rỗng (0 bytes).")
        if len(raw_bytes) > max_bytes:
            raise ValueError(f"Ảnh vượt quá kích thước tối đa {max_upload_size_mb} MB.")

        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        try:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                opened.verify()
            with Image.open(io.BytesIO(raw_bytes)) as opened2:
                rgb_img = ImageOps.exif_transpose(opened2).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Ảnh bị hỏng hoặc không đọc được: {exc}") from exc

    width, height = rgb_img.size
    if width < min_dimension or height < min_dimension:
        raise ValueError(f"Kích thước ảnh quá nhỏ ({width}x{height}px). Tối thiểu {min_dimension}x{min_dimension}px.")
    return rgb_img, img_name, path_str, sha256_hex


class ToolPredictor:
    """Bộ suy luận PyTorch phân loại hơn 30 loại dụng cụ cơ khí."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        device: str = "auto",
        default_confidence_threshold: float = CONFIDENCE_THRESHOLD,
        default_top_k: int = TOP_K,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
        self.device = resolve_device(device)
        self.default_confidence_threshold = float(default_confidence_threshold)
        self.default_top_k = int(default_top_k)
        self._bundles: Dict[Tuple[str, str], _LoadedModelBundle] = {}

    def _load_bundle(
        self,
        dataset_name: str,
        architecture: str,
        class_mapping_path: Optional[Path] = None,
    ) -> _LoadedModelBundle:
        ds = dataset_name.strip()
        arch = architecture.strip().lower()
        if ds not in DATASET_NAMES:
            raise ValueError(f"Dataset '{ds}' không hợp lệ. Hợp lệ: {DATASET_NAMES}")
        if arch not in SUPPORTED_ARCHITECTURES:
            raise ValueError(f"Kiến trúc '{arch}' không hợp lệ. Hợp lệ: {SUPPORTED_ARCHITECTURES}")

        run_dir = self.models_dir / ds / arch
        best_ckpt = run_dir / "best_model.pt"
        info_path = run_dir / "model_info.json"
        if not best_ckpt.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint {best_ckpt}")
        if not info_path.exists():
            raise FileNotFoundError(f"Không tìm thấy model_info.json tại {info_path}")

        info = _load_json(info_path)
        if info.get("status") != "completed":
            raise RuntimeError(f"Mô hình {ds}/{arch} chưa hoàn tất huấn luyện (status={info.get('status')}).")

        if class_mapping_path is not None:
            cm_path = Path(class_mapping_path)
        else:
            run_cm = run_dir / "class_mapping.json"
            ds_cm = self.models_dir / ds / "class_mapping.json"
            cm_path = run_cm if run_cm.exists() else ds_cm

        if not cm_path.exists():
            raise FileNotFoundError(f"Không tìm thấy class_mapping.json tại {cm_path}")

        class_mapping = _load_json(cm_path)
        class_to_id, id_to_class, vietnamese_names = _validate_class_mapping_dict(
            class_mapping, expected_dataset=ds, source_label=str(cm_path)
        )
        num_classes = len(class_to_id)

        checkpoint = torch.load(best_ckpt, map_location=self.device, weights_only=False)
        if "model_state_dict" not in checkpoint:
            raise ValueError(f"Checkpoint {best_ckpt} thiếu trường 'model_state_dict'.")

        ckpt_dataset = checkpoint.get("dataset_name")
        if ckpt_dataset is not None and str(ckpt_dataset) != ds:
            raise ValueError(f"Checkpoint thuộc dataset '{ckpt_dataset}', không khớp '{ds}'.")

        ckpt_class_to_id = checkpoint.get("class_to_id")
        if ckpt_class_to_id is not None and ckpt_class_to_id != class_to_id:
            raise ValueError(f"Strict class mapping mismatch giữa '{best_ckpt}' và '{cm_path}'.")

        model = build_model(architecture=arch, num_classes=num_classes, pretrained=False, freeze_backbone=False)
        out_features = _extract_classifier_out_features(model, arch)
        if out_features != num_classes:
            raise ValueError(f"Classifier output ({out_features}) != num_classes ({num_classes}).")

        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(self.device)
        model.eval()

        LOGGER.info("Loaded vision model bundle: dataset=%s arch=%s classes=%d", ds, arch, num_classes)
        return _LoadedModelBundle(
            dataset_name=ds,
            architecture=arch,
            model=model,
            transform=build_eval_transforms(arch),
            class_to_id=class_to_id,
            id_to_class=id_to_class,
            vietnamese_names=vietnamese_names,
            checkpoint_path=best_ckpt,
            device=self.device,
        )

    def get_bundle(
        self,
        dataset_name: str = "dataset_1",
        architecture: str = "efficientnet_b0",
        class_mapping_path: Optional[Path] = None,
    ) -> _LoadedModelBundle:
        key = (dataset_name.strip(), architecture.strip().lower())
        if class_mapping_path is not None:
            return self._load_bundle(key[0], key[1], class_mapping_path=class_mapping_path)
        if key not in self._bundles:
            self._bundles[key] = self._load_bundle(key[0], key[1])
        return self._bundles[key]

    def predict(
        self,
        image_source: ImageInput,
        dataset_name: str = "dataset_1",
        architecture: str = "efficientnet_b0",
        filename: Optional[str] = None,
        top_k: Optional[int] = None,
        confidence_threshold: Optional[float] = None,
        class_mapping_path: Optional[Path] = None,
    ) -> PredictionResult:
        threshold = float(confidence_threshold) if confidence_threshold is not None else self.default_confidence_threshold
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"confidence_threshold phải nằm trong (0, 1], nhận: {threshold}")
        k_req = int(top_k) if top_k is not None else self.default_top_k

        rgb_image, disp_name, path_str, sha256_hex = validate_and_load_image(image_source, filename=filename)
        bundle = self.get_bundle(dataset_name=dataset_name, architecture=architecture, class_mapping_path=class_mapping_path)

        tensor = bundle.transform(rgb_image).unsqueeze(0).to(bundle.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = bundle.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0)
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        top_scores, top_indices = torch.topk(probs, k=min(k_req, probs.numel()))
        candidates: List[PredictionCandidate] = []
        for rank_idx, (score_t, cls_t) in enumerate(zip(top_scores, top_indices), start=1):
            cls_id = int(cls_t.item())
            conf = float(score_t.item())
            label_en = bundle.id_to_class[cls_id]
            label_vi = bundle.vietnamese_names.get(label_en) or get_vietnamese_label(label_en)
            candidates.append(
                PredictionCandidate(
                    rank=rank_idx,
                    class_id=cls_id,
                    label=label_en,
                    label_vi=label_vi,
                    confidence=round(conf, 4),
                    confidence_percent=round(conf * 100.0, 2),
                )
            )

        best = candidates[0]
        is_uncertain = best.confidence < threshold
        uncertainty_msg = ""
        if is_uncertain:
            uncertainty_msg = (
                f"Độ tin cậy nhận diện thấp ({best.confidence_percent:.2f}% < ngưỡng {threshold * 100:.0f}%). "
                "Vui lòng chụp ảnh rõ nét hơn hoặc chọn góc trực diện dụng cụ."
            )

        return PredictionResult(
            dataset_name=bundle.dataset_name,
            architecture=bundle.architecture,
            image_filename=disp_name,
            image_path=path_str,
            image_sha256=sha256_hex,
            predicted_label=best.label,
            predicted_label_vi=best.label_vi,
            confidence=best.confidence,
            is_uncertain=is_uncertain,
            confidence_threshold=threshold,
            uncertainty_message=uncertainty_msg,
            top_predictions=candidates,
            inference_time_ms=infer_ms,
            checkpoint_path=str(bundle.checkpoint_path),
        )
