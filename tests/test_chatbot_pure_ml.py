"""
Kiểm thử toàn diện hệ thống MECH AI Pure ML (Không RAG, Không LLM API):
- Hơn 30 dụng cụ cơ khí (>35) trong data/tools.json & data/answers.json
- Mô hình ML phân loại ý định TF-IDF + LogisticRegression (models/intent_pipeline.joblib)
- Model Router 15 checkpoint PyTorch CNN (3 datasets × 5 kiến trúc) & strict class mapping
- Trò chuyện nhiều lượt khi người dùng gửi ảnh & câu hỏi nối tiếp + lưu lịch sử SQLite
- Xác nhận zero phụ thuộc RAG / FAISS / Sentence-Transformers / OpenAI trong runtime.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from chatbot.config import CONFIDENCE_THRESHOLD, DATA_DIR, INTENT_MODEL_PATH, MODELS_DIR
from chatbot.database import MechAIDatabase
from chatbot.intent_predictor import IntentPredictor
from chatbot.knowledge_repository import KnowledgeRepository
from chatbot.model_router import ModelRouter
from chatbot.service import ChatService, UploadedImagePayload
from chatbot.tool_matcher import ToolMatcher
from chatbot.vision_predictor import ToolPredictor
from training.vision.labels_vi import get_vietnamese_folder_name


def test_over_30_mechanical_tools_and_no_rag_or_llm_dependencies() -> None:
    knowledge = KnowledgeRepository.load(DATA_DIR / "tools.json", DATA_DIR / "answers.json")
    mech_tools = [k for k, v in knowledge.tools.items() if v.get("is_mechanical_tool", True)]
    assert len(mech_tools) >= 31, f"Cần > 30 dụng cụ cơ khí, hiện có {len(mech_tools)}"

    for tid in mech_tools:
        for intent in ("cong_dung", "cach_chon", "huong_dan", "bao_quan", "an_toan"):
            ans = knowledge.find_answer(tid, intent)
            assert ans is not None and ans.text.strip(), f"Thiếu {tid}.{intent}"

    # Verify runtime codebase does NOT reference RAG/FAISS/OpenAI anywhere
    forbidden_tokens = ("faiss", "sentence_transformers", "from openai", "RagRetriever")
    for folder in (ROOT_DIR / "chatbot", ROOT_DIR / "frontend", ROOT_DIR / "training"):
        for py_file in folder.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for tok in forbidden_tokens:
                assert tok not in content, f"Phát hiện phụ thuộc RAG/LLM '{tok}' trong {py_file}"


def test_tool_matcher_and_intent_ml_pipeline(tmp_path: Path) -> None:
    knowledge = KnowledgeRepository.load(DATA_DIR / "tools.json", DATA_DIR / "answers.json")
    matcher = ToolMatcher(knowledge.tools)

    # Longest-span match must resolve "búa nhổ đinh" cleanly without false split into "búa" + "đinh"
    assert matcher.find("Búa nhổ đinh dùng để làm gì?") == ["claw_hammer"]
    assert matcher.find("cách bảo quản thước cặp du xích") == ["vernier_calipers"]
    assert matcher.find("Cờ lê cố định và mỏ lết khác gì nhau?") == ["non_adjustable_wrench", "adjustable_wrench"]

    assert INTENT_MODEL_PATH.is_file(), "Missing trained models/intent_pipeline.joblib"
    predictor = IntentPredictor.load(INTENT_MODEL_PATH)
    assert predictor.predict("Mỏ lết dùng để làm gì?") == "cong_dung"
    assert predictor.predict("Trước khi dùng máy khoan cần lưu ý an toàn PPE gì?") == "an_toan"
    assert predictor.predict("Sau khi đo thước cặp xong bảo quản như thế nào?") == "bao_quan"


def test_model_router_15_checkpoints_and_strict_mapping(tmp_path: Path) -> None:
    db = MechAIDatabase(tmp_path / "router.db")
    vision = ToolPredictor(models_dir=MODELS_DIR, device="cpu")
    router = ModelRouter(models_dir=MODELS_DIR, db=db, predictor=vision)

    catalog = router.discover_valid_models()
    assert set(catalog.keys()) == {"dataset_1", "dataset_2", "dataset_3"}
    assert sum(len(v) for v in catalog.values()) == 15

    # Text-only must NOT run CNN vision model
    text_route = router.route(question="Mỏ lết dùng làm gì?", image_source=None)
    assert text_route.used_vision is False
    assert text_route.prediction is None

    # Cross-dataset mapping violation must still be blocked cleanly
    wrench_img = sorted(
        (ROOT_DIR / "data" / "processed" / "dataset_1" / "test" / get_vietnamese_folder_name("Adjustable Wrench")).glob("*.jpg")
    )[0]
    with pytest.raises(ValueError, match="Strict class mapping violation"):
        vision.predict(
            wrench_img,
            dataset_name="dataset_1",
            architecture="efficientnet_b0",
            class_mapping_path=MODELS_DIR / "dataset_2" / "class_mapping.json",
        )

    # Auto-routing Dataset 1 (Adjustable Wrench) & Dataset 3 (Drill)
    d1 = router.route(question="Đây là gì?", image_source=wrench_img)
    assert d1.selected_dataset == "dataset_1"
    assert d1.prediction is not None and d1.prediction.predicted_label == "Adjustable Wrench"

    drill_img = sorted(
        (ROOT_DIR / "data" / "processed" / "dataset_3" / "test" / get_vietnamese_folder_name("Drill")).glob("*.jpg")
    )[0]
    d3 = router.route(question="Nhận diện dụng cụ này", image_source=drill_img)
    assert d3.selected_dataset == "dataset_3"
    assert d3.prediction is not None and d3.prediction.predicted_label == "Drill"

    # Regression check: Dataset 2 Gasoline Can must NOT be overridden by closed-set OOD false positives in Dataset 1/3
    gas_can_dir = ROOT_DIR / "data" / "processed" / "dataset_2" / "test" / get_vietnamese_folder_name("Gasoline Can")
    for fname in ("Gasoline can (119)_00022.jpg", "Gasoline can (150)_00056.jpg"):
        gas_img = gas_can_dir / fname
        d2 = router.route(question="", image_source=gas_img)
        assert d2.selected_dataset == "dataset_2"
        assert d2.prediction is not None and d2.prediction.predicted_label == "Gasoline Can"


def test_conversational_image_upload_followup_pending_intent_and_sqlite(tmp_path: Path) -> None:
    knowledge = KnowledgeRepository.load(DATA_DIR / "tools.json", DATA_DIR / "answers.json")
    intent_pred = IntentPredictor.load(INTENT_MODEL_PATH)
    db = MechAIDatabase(tmp_path / "chat_ml.db")
    # Seed tools rows needed by FK active_tool_id cleanly
    with db.connect() as conn:
        from chatbot.database import utc_now_iso

        now = utc_now_iso()
        conn.execute(
            "INSERT INTO tool_categories (slug, name_vi, name_en, description, created_at) VALUES ('wrench', 'Cờ lê', 'Wrenches', '', ?)",
            (now,),
        )
        cat_id = conn.execute("SELECT id FROM tool_categories WHERE slug='wrench'").fetchone()[0]
        conn.execute(
            "INSERT INTO tools (tool_key, category_id, name_en, name_vi, dataset_labels_json, summary, is_mechanical_tool, created_at, updated_at) "
            "VALUES ('adjustable_wrench', ?, 'Adjustable Wrench', 'Mỏ lết (Cờ lê điều chỉnh)', '[\"Adjustable Wrench\"]', '', 1, ?, ?)",
            (cat_id, now, now),
        )

    vision = ToolPredictor(models_dir=MODELS_DIR, device="cpu")
    router = ModelRouter(models_dir=MODELS_DIR, db=db, predictor=vision)
    service = ChatService(
        matcher=ToolMatcher(knowledge.tools),
        predictor=intent_pred,
        knowledge=knowledge,
        router=router,
        db=db,
        uploads_dir=tmp_path / "uploads",
    )

    conv = service.create_new_conversation()
    sid = str(conv["session_id"])

    # Turn 1: User sends real Adjustable Wrench photo without naming it
    wrench_img = sorted(
        (ROOT_DIR / "data" / "processed" / "dataset_1" / "test" / get_vietnamese_folder_name("Adjustable Wrench")).glob("*.jpg")
    )[0]
    res1 = service.process_turn(
        session_id=sid,
        user_text="",
        images=[UploadedImagePayload(filename=wrench_img.name, data=wrench_img.read_bytes())],
    )
    assert res1.reply.status == "answered"
    assert "Bộ dữ liệu 1" in res1.reply.text
    assert "Adjustable Wrench" in res1.reply.text
    assert Path(res1.attachments[0].saved_path).exists()

    # Turn 2: Follow-up asking safety WITHOUT repeating tool name -> remembers Adjustable Wrench from image!
    res2 = service.process_turn(session_id=sid, user_text="Dụng cụ này cần lưu ý an toàn lao động gì?")
    assert res2.reply.status == "answered"
    assert res2.reply.intent == "an_toan"
    assert "mỏ lết" in res2.reply.text.lower() or "hàm cố định" in res2.reply.text.lower()

    # Turn 3: New conversation tests pending intent ("Cách bảo quản như thế nào?" -> "thước cặp")
    conv2 = service.create_new_conversation()
    sid2 = str(conv2["session_id"])
    ask_no_tool = service.process_turn(session_id=sid2, user_text="Cách bảo quản như thế nào cho bền?")
    assert ask_no_tool.reply.status == "needs_tool"

    follow_tool = service.process_turn(session_id=sid2, user_text="thước cặp")
    assert follow_tool.reply.status == "answered"
    assert follow_tool.reply.intent == "bao_quan"
    assert "Thước cặp" in follow_tool.reply.text

    # Turn 4: Default threshold must be 80% and low-confidence / unrecognized image must warn without answering tool info
    assert CONFIDENCE_THRESHOLD == pytest.approx(0.80)
    blank = tmp_path / "blank.png"
    Image.new("RGB", (96, 96), color=(235, 235, 235)).save(blank)
    uncertain = service.process_turn(
        session_id=sid2,
        images=[UploadedImagePayload(filename="blank.png", data=blank.read_bytes())],
        confidence_threshold=0.9999,
    )
    assert uncertain.reply.status == "uncertain"
    assert "Chưa đủ độ tin cậy" in uncertain.reply.text
    assert "Hướng dẫn sử dụng:" not in uncertain.reply.text
    assert "Bạn có thể hỏi tiếp" not in uncertain.reply.text

    # Simulated 75% (< 80%) prediction with default 80% threshold must refuse to answer and notify user
    class _LowConfRouter:
        def route(self, **kwargs):
            from chatbot.model_router import ModelRouteDecision
            from chatbot.vision_predictor import PredictionCandidate, PredictionResult

            if kwargs.get("image_source") is None:
                return ModelRouteDecision(
                    route_type="text_intent_ml",
                    selected_dataset=None,
                    selected_architecture=None,
                    reason="text only",
                    used_vision=False,
                )
            thr = float(kwargs.get("confidence_threshold") or CONFIDENCE_THRESHOLD)
            conf = 0.75
            pred = PredictionResult(
                dataset_name="dataset_1",
                architecture="resnet50",
                image_filename="blurry_tool.png",
                image_path="",
                image_sha256="deadbeef",
                predicted_label="Adjustable Wrench",
                predicted_label_vi="Mỏ lết (Cờ lê điều chỉnh)",
                confidence=conf,
                is_uncertain=conf < thr,
                confidence_threshold=thr,
                uncertainty_message="Độ tin cậy thấp < 80%",
                top_predictions=[
                    PredictionCandidate(
                        rank=1,
                        class_id=0,
                        label="Adjustable Wrench",
                        label_vi="Mỏ lết (Cờ lê điều chỉnh)",
                        confidence=conf,
                        confidence_percent=75.0,
                    )
                ],
                inference_time_ms=10.0,
                checkpoint_path="models/dataset_1/resnet50/best_model.pt",
            )
            return ModelRouteDecision(
                route_type="vision_intent_ml",
                selected_dataset="dataset_1",
                selected_architecture="resnet50",
                reason="low confidence test",
                prediction=pred,
                candidate_predictions=[pred],
                used_vision=True,
            )

    low_service = ChatService(
        matcher=ToolMatcher(knowledge.tools),
        predictor=intent_pred,
        knowledge=knowledge,
        router=_LowConfRouter(),
        db=db,
        uploads_dir=tmp_path / "uploads_low",
    )
    conv_low = low_service.create_new_conversation()
    low_res = low_service.process_turn(
        session_id=str(conv_low["session_id"]),
        user_text="đây là gì và cách dùng?",
        images=[UploadedImagePayload(filename="blurry_tool.png", data=blank.read_bytes())],
    )
    assert low_res.reply.status == "uncertain"
    assert "80%" in low_res.reply.text
    assert "75.0%" in low_res.reply.text
    assert "Công dụng:" not in low_res.reply.text
    assert "Hướng dẫn sử dụng:" not in low_res.reply.text

    # Verify history reload preserves uploaded image attachment
    _, reloaded_msgs, _ = service.load_conversation_messages(sid)
    assert len(reloaded_msgs) == 4
    assert len(reloaded_msgs[0]["attachments"]) == 1
    assert Path(reloaded_msgs[0]["attachments"][0]["saved_path"]).exists()


def test_simultaneous_image_and_multi_intent_question_with_typos(tmp_path: Path) -> None:
    knowledge = KnowledgeRepository.load(DATA_DIR / "tools.json", DATA_DIR / "answers.json")
    intent_pred = IntentPredictor.load(INTENT_MODEL_PATH)

    assert intent_pred.predict_multi("đây là sản phẩm gì và cách sửa dụng như thế nào") == [
        "cong_dung",
        "huong_dan",
    ]

    db = MechAIDatabase(tmp_path / "combo.db")
    vision = ToolPredictor(models_dir=MODELS_DIR, device="cpu")
    router = ModelRouter(models_dir=MODELS_DIR, db=db, predictor=vision)
    service = ChatService(
        matcher=ToolMatcher(knowledge.tools),
        predictor=intent_pred,
        knowledge=knowledge,
        router=router,
        db=db,
        uploads_dir=tmp_path / "uploads",
    )

    conv = service.create_new_conversation()
    sid = str(conv["session_id"])
    wrench_img = sorted(
        (ROOT_DIR / "data" / "processed" / "dataset_1" / "test" / get_vietnamese_folder_name("Adjustable Wrench")).glob("*.jpg")
    )[0]

    res = service.process_turn(
        session_id=sid,
        user_text="đây là sản phẩm gì và cách sửa dụng như thế nào",
        images=[UploadedImagePayload(filename=wrench_img.name, data=wrench_img.read_bytes())],
    )
    assert res.reply.status == "answered"
    assert res.reply.intent == "cong_dung,huong_dan"
    assert "Bộ dữ liệu 1" in res.reply.text
    assert "Adjustable Wrench" in res.reply.text
    assert "Công dụng" in res.reply.text
    assert "Hướng dẫn sử dụng" in res.reply.text
    assert len(res.attachments) == 1 and Path(res.attachments[0].saved_path).exists()


def test_intent_temporal_modifier_invalid_image_with_text_and_stale_context_reset(tmp_path: Path) -> None:
    knowledge = KnowledgeRepository.load(DATA_DIR / "tools.json", DATA_DIR / "answers.json")
    intent_pred = IntentPredictor.load(INTENT_MODEL_PATH)

    # 1. "khi sử dụng" trong "an toàn khi sử dụng" không được kích hoạt nhầm huong_dan
    assert intent_pred.predict_multi("an toàn khi sử dụng và bảo quản như thê snào") == [
        "an_toan",
        "bao_quan",
    ]
    assert intent_pred.predict_multi("dụng này là gì") == ["cong_dung"]

    db = MechAIDatabase(tmp_path / "regression.db")
    with db.connect() as conn:
        from chatbot.database import utc_now_iso

        now = utc_now_iso()
        conn.execute(
            "INSERT INTO tool_categories (slug, name_vi, name_en, description, created_at) VALUES ('wrench', 'Cờ lê', 'Wrenches', '', ?)",
            (now,),
        )
        cat_id = conn.execute("SELECT id FROM tool_categories WHERE slug='wrench'").fetchone()[0]
        conn.execute(
            "INSERT INTO tools (tool_key, category_id, name_en, name_vi, dataset_labels_json, summary, is_mechanical_tool, created_at, updated_at) "
            "VALUES ('adjustable_wrench', ?, 'Adjustable Wrench', 'Mỏ lết (Cờ lê điều chỉnh)', '[\"Adjustable Wrench\"]', '', 1, ?, ?)",
            (cat_id, now, now),
        )

    vision = ToolPredictor(models_dir=MODELS_DIR, device="cpu")
    router = ModelRouter(models_dir=MODELS_DIR, db=db, predictor=vision)
    service = ChatService(
        matcher=ToolMatcher(knowledge.tools),
        predictor=intent_pred,
        knowledge=knowledge,
        router=router,
        db=db,
        uploads_dir=tmp_path / "uploads_reg",
    )

    conv = service.create_new_conversation()
    sid = str(conv["session_id"])

    # 2. Gửi ảnh hợp lệ -> gán active_tool_id; sau đó gửi ảnh mờ/blank -> phải xóa active_tool_id cũ!
    wrench_img = sorted(
        (ROOT_DIR / "data" / "processed" / "dataset_1" / "test" / get_vietnamese_folder_name("Adjustable Wrench")).glob("*.jpg")
    )[0]
    ok_res = service.process_turn(
        session_id=sid,
        images=[UploadedImagePayload(filename=wrench_img.name, data=wrench_img.read_bytes())],
    )
    assert ok_res.reply.status == "answered"
    assert db.get_conversation_by_session(sid)["active_tool_id"] is not None

    blank = tmp_path / "blank_reg.png"
    Image.new("RGB", (96, 96), color=(235, 235, 235)).save(blank)
    uncertain_res = service.process_turn(
        session_id=sid,
        images=[UploadedImagePayload(filename="blank_reg.png", data=blank.read_bytes())],
    )
    assert uncertain_res.reply.status == "uncertain"
    assert db.get_conversation_by_session(sid)["active_tool_id"] is None

    # 3. Gửi ảnh hỏng/sai định dạng kèm câu hỏi văn bản -> phải báo invalid_image rõ ràng, không bỏ qua âm thầm
    bad_res = service.process_turn(
        session_id=sid,
        user_text="đây là gì và cách dùng?",
        images=[UploadedImagePayload(filename="broken.gif", data=b"not an image")],
    )
    assert bad_res.reply.status == "invalid_image"
    assert "Không thể xử lý hình ảnh đã tải lên" in bad_res.reply.text
