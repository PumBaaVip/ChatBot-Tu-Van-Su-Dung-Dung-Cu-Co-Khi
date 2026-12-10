"""
Dịch vụ điều phối trung tâm của MECH AI (Pure ML: Vision CNN + NLP Intent ML + SQLite).

Không sử dụng RAG, FAISS hay LLM API trả phí.
Hỗ trợ nhận diện hơn 30 loại dụng cụ cơ khí qua ảnh (3 dataset × 5 CNN) và
trò chuyện nhiều lượt dựa trên mô hình TF-IDF + LogisticRegression + kho tri thức JSON/SQLite.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from chatbot.config import ALLOWED_IMAGE_EXTENSIONS, CONFIDENCE_THRESHOLD, UPLOADS_DIR
from chatbot.database import MechAIDatabase
from chatbot.intent_predictor import IntentPredictor
from chatbot.knowledge_repository import KnowledgeRepository
from chatbot.model_router import DATASET_DISPLAY_NAMES, ModelRouteDecision, ModelRouter
from chatbot.text_normalizer import normalize_text
from chatbot.tool_matcher import ToolMatcher
from chatbot.vision_predictor import validate_and_load_image

INITIAL_GREETING_VI = (
    "Xin chào! Tôi là MECH AI – trợ lý tư vấn dụng cụ cơ khí. "
    "Bạn đang cần tìm hiểu, lựa chọn hay sử dụng loại dụng cụ nào? "
    "Hãy đặt câu hỏi hoặc gửi hình ảnh để tôi hỗ trợ nhé!"
)

SUGGESTED_QUESTIONS_VI: List[Tuple[str, str]] = [
    ("Công dụng của mỏ lết?", "Mỏ lết dùng để làm gì?"),
    ("Cách chọn cờ lê vs mỏ lết?", "Khi tháo bu lông rỉ sét nên chọn cờ lê cố định hay mỏ lết điều chỉnh?"),
    ("Cách sử dụng thước cặp?", "Hướng dẫn sử dụng thước cặp đúng kỹ thuật?"),
    ("An toàn máy khoan cầm tay?", "An toàn lao động khi sử dụng máy khoan cầm tay cần chú ý gì?"),
]

INTENT_TITLES_VI: Dict[str, str] = {
    "cong_dung": "Công dụng",
    "cach_chon": "Cách chọn",
    "huong_dan": "Hướng dẫn sử dụng",
    "bao_quan": "Cách bảo quản",
    "an_toan": "Lưu ý an toàn lao động & PPE",
}

_FOLLOWUP_HINTS = (
    "dung cu nay",
    "cai nay",
    "mon nay",
    "loai nay",
    "no ",
    "trong anh",
    "hinh nay",
    "vua nhan dien",
    "cong dung",
    "cach chon",
    "chon loai",
    "huong dan",
    "cach dung",
    "su dung",
    "bao quan",
    "an toan",
    "luu y",
    "rui ro",
    "bao ho",
    "ppe",
)

_GREETING_WORDS = {"xin chao", "chao", "hello", "hi", "chao ban", "chao chatbot"}


@dataclass(frozen=True)
class Reply:
    """Kết quả trả lời chuẩn cho từng lượt hỏi-đáp (tương thích kiến trúc DoAn2_Khanh)."""

    text: str
    status: str
    source: Optional[str] = None
    tool_id: Optional[str] = None
    intent: Optional[str] = None


@dataclass
class UploadedImagePayload:
    filename: str
    data: bytes


@dataclass
class TurnAttachment:
    filename: str
    saved_path: str
    sha256: str = ""
    dataset_name: str = ""
    architecture: str = ""
    predicted_label: str = ""
    predicted_label_vi: str = ""
    confidence: float = 0.0
    is_uncertain: bool = False
    route_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TurnResult:
    session_id: str
    conversation_id: int
    user_message_id: int
    assistant_message_id: int
    user_text: str
    reply: Reply
    attachments: List[TurnAttachment] = field(default_factory=list)
    route_decisions: List[ModelRouteDecision] = field(default_factory=list)
    latency_ms: float = 0.0


class ChatService:
    """Điều phối nhận diện ảnh ML + phân loại ý định ML + tri thức JSON + lịch sử SQLite."""

    def __init__(
        self,
        matcher: ToolMatcher,
        predictor: IntentPredictor,
        knowledge: KnowledgeRepository,
        router: Optional[ModelRouter] = None,
        db: Optional[MechAIDatabase] = None,
        uploads_dir: Optional[Path] = None,
    ) -> None:
        self.matcher = matcher
        self.predictor = predictor
        self.knowledge = knowledge
        self.db = db or MechAIDatabase()
        self.router = router or ModelRouter(db=self.db)
        self.uploads_dir = Path(uploads_dir) if uploads_dir is not None else UPLOADS_DIR
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        # Lưu ý định đang chờ theo từng session_id khi chatbot hỏi lại tên dụng cụ
        self._pending_intents: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Quản lý tài khoản người dùng
    # ------------------------------------------------------------------
    def register_account(self, username: str, password: str, full_name: str = "") -> Dict[str, Any]:
        """Đăng ký tài khoản mới và tự động tạo cuộc trò chuyện khởi đầu cho tài khoản."""
        user = self.db.create_user(username=username, password=password, full_name=full_name)
        return user

    def login_account(self, username: str, password: str) -> Dict[str, Any]:
        """Xác thực đăng nhập và trả về thông tin tài khoản."""
        user = self.db.authenticate_user(username=username, password=password)
        if user is None:
            raise ValueError("Tên đăng nhập hoặc mật khẩu không đúng.")
        return user

    # ------------------------------------------------------------------
    # Quản lý lịch sử cuộc trò chuyện trong SQLite (gắn theo user_id)
    # ------------------------------------------------------------------
    def create_new_conversation(
        self, title: str = "Cuộc trò chuyện mới", user_id: Optional[int] = None
    ) -> Dict[str, Any]:
        session_id = f"chat_{uuid.uuid4().hex[:12]}"
        return self.db.get_or_create_conversation(
            session_id=session_id,
            title=title,
            llm_provider="ml_intent_vision",
            user_id=user_id,
        )

    def ensure_conversation(
        self, session_id: Optional[str], user_id: Optional[int] = None
    ) -> Dict[str, Any]:
        sid = (session_id or "").strip() or f"chat_{uuid.uuid4().hex[:12]}"
        try:
            return self.db.get_or_create_conversation(
                session_id=sid,
                title="Cuộc trò chuyện mới",
                llm_provider="ml_intent_vision",
                user_id=user_id,
            )
        except PermissionError:
            fresh_sid = f"chat_{uuid.uuid4().hex[:12]}"
            return self.db.get_or_create_conversation(
                session_id=fresh_sid,
                title="Cuộc trò chuyện mới",
                llm_provider="ml_intent_vision",
                user_id=user_id,
            )

    def list_conversations_summary(
        self, limit: int = 50, user_id: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        convs = self.db.list_conversations(limit=limit, user_id=user_id)
        enriched: List[Dict[str, Any]] = []
        for conv in convs:
            msgs = self.db.list_chat_messages(int(conv["id"]))
            item = dict(conv)
            item["message_count"] = len(msgs)
            item["last_preview"] = msgs[-1]["content"][:60].replace("\n", " ") if msgs else ""
            enriched.append(item)
        return enriched

    def rename_conversation(
        self, session_id: str, new_title: str, user_id: Optional[int] = None
    ) -> bool:
        clean = new_title.strip()
        if not clean:
            return False
        conv = self.db.get_conversation_by_session(session_id)
        if conv is None:
            return False
        if user_id is not None and conv.get("user_id") != int(user_id):
            return False
        return self.db.update_conversation(conversation_id=int(conv["id"]), title=clean[:80])

    def delete_conversation(self, session_id: str, user_id: Optional[int] = None) -> bool:
        conv = self.db.get_conversation_by_session(session_id)
        if conv is None:
            return False
        if user_id is not None and conv.get("user_id") != int(user_id):
            return False
        self._pending_intents.pop(session_id, None)
        ok = self.db.delete_conversation(int(conv["id"]))
        sess_upload_dir = self.uploads_dir / session_id
        if ok and sess_upload_dir.exists():
            for child in sess_upload_dir.glob("*"):
                try:
                    child.unlink()
                except OSError:
                    pass
            try:
                sess_upload_dir.rmdir()
            except OSError:
                pass
        return ok

    def load_conversation_messages(
        self, session_id: str, user_id: Optional[int] = None
    ) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        conv = self.db.get_conversation_by_session(session_id)
        if conv is None:
            return None, [], None
        if user_id is not None and conv.get("user_id") != int(user_id):
            return None, [], None

        conv_id = int(conv["id"])
        raw_msgs = self.db.list_chat_messages(conv_id)
        ui_messages: List[Dict[str, Any]] = []

        for row in raw_msgs:
            try:
                parsed_meta = json.loads(row.get("sources_json") or "[]")
            except json.JSONDecodeError:
                parsed_meta = []

            if row["role"] == "user":
                attachments: List[Dict[str, Any]] = []
                if isinstance(parsed_meta, dict) and "attachments" in parsed_meta:
                    attachments = parsed_meta.get("attachments") or []
                elif isinstance(parsed_meta, list):
                    attachments = [
                        item for item in parsed_meta if isinstance(item, dict) and "saved_path" in item
                    ]
                ui_messages.append(
                    {
                        "role": "user",
                        "content": row["content"],
                        "attachments": attachments,
                        "created_at": row["created_at"],
                        "message_id": row["id"],
                    }
                )
            elif row["role"] == "assistant":
                extra_meta = parsed_meta if isinstance(parsed_meta, dict) else {}
                ui_messages.append(
                    {
                        "role": "assistant",
                        "content": row["content"],
                        "source": extra_meta.get("source"),
                        "sources": extra_meta.get("sources") or (parsed_meta if isinstance(parsed_meta, list) else []),
                        "vision_summary": extra_meta.get("vision_summary") or [],
                        "status": extra_meta.get("status", "answered"),
                        "intent": extra_meta.get("intent"),
                        "latency_ms": row.get("latency_ms"),
                        "created_at": row["created_at"],
                        "message_id": row["id"],
                        "prediction_id": row.get("related_prediction_id"),
                    }
                )

        recent_preds = self.db.list_model_results(conversation_id=conv_id, limit=1)
        return conv, ui_messages, (recent_preds[0] if recent_preds else None)

    # ------------------------------------------------------------------
    # Xử lý câu hỏi văn bản (không có ảnh) -> tương thích trực tiếp `reply(msg)`
    # ------------------------------------------------------------------
    def _resolve_active_tool_key(self, conv: Optional[Dict[str, Any]]) -> Optional[str]:
        if not conv or not conv.get("active_tool_id"):
            return None
        return self.db.get_tool_key_by_id(int(conv["active_tool_id"]))

    @staticmethod
    def _should_use_active_tool(question: str) -> bool:
        norm = f" {normalize_text(question)} "
        return any(hint in norm for hint in _FOLLOWUP_HINTS)

    def reply(self, message: str, session_id: Optional[str] = None) -> Reply:
        clean = (message or "").strip()
        if not clean:
            return Reply("Bạn hãy nhập một câu hỏi hoặc gửi hình ảnh dụng cụ cơ khí.", "empty")

        norm = normalize_text(clean)
        if norm in _GREETING_WORDS:
            return Reply(INITIAL_GREETING_VI, "greeting")

        conv = self.db.get_conversation_by_session(session_id) if session_id else None
        active_tool_id = self._resolve_active_tool_key(conv)

        tools = self.matcher.find(clean)
        intents = self.predictor.predict_multi(clean)
        intent = intents[0] if intents else None

        # Trường hợp không nhắc tên dụng cụ rõ ràng:
        if not tools:
            # Nếu người dùng đang trả lời câu hỏi gợi ý bằng một câu hỏi tiếp nối sau khi vừa gửi ảnh
            if active_tool_id and (self._should_use_active_tool(clean) or len(intents) >= 1):
                tools = [active_tool_id]
            else:
                if intent is not None and session_id:
                    self._pending_intents[session_id] = intent
                sample_names = ", ".join(
                    t["name"] for t in list(self.knowledge.tools.values())[:10]
                )
                return Reply(
                    f"Bạn muốn hỏi về dụng cụ cơ khí nào? Hãy nêu tên dụng cụ hoặc gửi hình ảnh bằng nút **(+)** bên dưới "
                    f"(hệ thống hỗ trợ **{len(self.knowledge.tools)}** loại dụng cụ như: {sample_names}, ...).",
                    "needs_tool",
                    intent=intent,
                )

        # Khôi phục ý định đang chờ ở lượt trước nếu lượt này người dùng chỉ gõ ngắn gọn tên dụng cụ (ví dụ: "mỏ lết")
        if not intents and session_id and session_id in self._pending_intents:
            pending = self._pending_intents.pop(session_id)
            intents = [pending]
            intent = pending
        elif intents and session_id:
            self._pending_intents.pop(session_id, None)

        # Nếu nhắc đúng 2 dụng cụ (ví dụ so sánh / hỏi chung): trả lời cho từng dụng cụ theo ý định
        if len(tools) >= 2:
            chosen_intent = intent or "cong_dung"
            blocks: List[str] = []
            first_source: Optional[str] = None
            heading = INTENT_TITLES_VI.get(chosen_intent, chosen_intent)
            for tid in tools[:3]:
                t_name = self.knowledge.tools.get(tid, {}).get("name", tid)
                ans = self.knowledge.find_answer(tid, chosen_intent)
                if ans:
                    blocks.append(f"### {t_name} — {heading}\n{ans.text}")
                    if first_source is None:
                        first_source = ans.source
            if blocks:
                return Reply("\n\n".join(blocks), "answered", source=first_source, tool_id=tools[0], intent=chosen_intent)
            return Reply("Bạn hãy hỏi rõ hơn về từng dụng cụ hoặc nêu khía cạnh muốn tìm hiểu.", "multiple_tools")

        tool_id = tools[0]
        tool_name = self.knowledge.tools.get(tool_id, {}).get("name", tool_id)

        # Nếu có dụng cụ nhưng ý định chưa rõ -> nếu chỉ gõ mỗi tên dụng cụ (1-4 từ), trả về tổng quan; ngược lại hỏi lại ý định
        if not intents:
            word_count = len(normalize_text(clean).split())
            if word_count <= 4:
                overview = self.knowledge.get_tool_overview(tool_id)
                return Reply(
                    f"### {overview['name']} ({overview['name_en']})\n\n{overview['markdown']}",
                    "answered",
                    source=overview["source"] or None,
                    tool_id=tool_id,
                    intent="tong_quan",
                )
            return Reply(
                f"Bạn muốn tìm hiểu nội dung nào về **{tool_name}**: **công dụng**, **cách chọn**, **hướng dẫn sử dụng**, **bảo quản** hay **an toàn lao động**?",
                "needs_intent",
                tool_id=tool_id,
            )

        if len(intents) > 1:
            parts: List[str] = [f"**{tool_name}:**"]
            first_src: Optional[str] = None
            for it in intents:
                ans = self.knowledge.find_answer(tool_id, it)
                if ans:
                    heading = INTENT_TITLES_VI.get(it, it)
                    parts.append(f"- **{heading}:** {ans.text}")
                    if first_src is None:
                        first_src = ans.source
            if len(parts) > 1:
                return Reply("\n\n".join(parts), "answered", source=first_src, tool_id=tool_id, intent=",".join(intents))

        assert intent is not None
        answer = self.knowledge.find_answer(tool_id, intent)
        if answer is None:
            overview = self.knowledge.get_tool_overview(tool_id)
            return Reply(
                f"### {overview['name']} ({overview['name_en']})\n\n{overview['markdown']}",
                "answered",
                source=overview["source"] or None,
                tool_id=tool_id,
                intent="tong_quan",
            )

        heading = INTENT_TITLES_VI.get(intent, intent)
        formatted = f"**{tool_name} — {heading}:**\n\n{answer.text}"
        return Reply(formatted, "answered", source=answer.source, tool_id=tool_id, intent=intent)

    # ------------------------------------------------------------------
    # Xử lý trọn vẹn 1 lượt hội thoại (Hỗ trợ cả Ảnh + Văn bản + Lưu SQLite)
    # ------------------------------------------------------------------
    def _save_uploaded_image(self, session_id: str, payload: UploadedImagePayload) -> Path:
        rgb_img, clean_name, _, _ = validate_and_load_image(payload.data, filename=payload.filename)
        sess_dir = self.uploads_dir / session_id
        sess_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(clean_name).suffix.lower() or ".png"
        if suffix not in ALLOWED_IMAGE_EXTENSIONS:
            suffix = ".png"
        saved_path = sess_dir / f"{uuid.uuid4().hex[:10]}_{Path(clean_name).stem}{suffix}"
        rgb_img.save(saved_path)
        return saved_path

    def process_turn(
        self,
        session_id: str,
        user_text: str = "",
        images: Sequence[UploadedImagePayload] = (),
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        user_id: Optional[int] = None,
    ) -> TurnResult:
        t0 = time.perf_counter()
        clean_text = (user_text or "").strip()
        if not clean_text and not images:
            raise ValueError("Vui lòng nhập câu hỏi hoặc tải lên ít nhất một hình ảnh dụng cụ.")

        conv = self.ensure_conversation(session_id, user_id=user_id)
        conv_id = int(conv["id"])
        sess_id = str(conv["session_id"])

        display_user_text = clean_text or "Nhận diện dụng cụ trong hình ảnh và tư vấn chi tiết."

        attachments: List[TurnAttachment] = []
        route_decisions: List[ModelRouteDecision] = []
        latest_pred_id: Optional[int] = None
        first_confident_tool_id_str: Optional[str] = None
        first_confident_db_tool_id: Optional[int] = None
        first_confident_title: Optional[str] = None
        image_errors: List[str] = []

        # 1. Xử lý hình ảnh bằng Model Router (chọn từ 15 checkpoint ML đã huấn luyện)
        for img_payload in images:
            try:
                saved_path = self._save_uploaded_image(sess_id, img_payload)
                decision = self.router.route(
                    question=clean_text,
                    image_source=saved_path,
                    filename=img_payload.filename,
                    confidence_threshold=confidence_threshold,
                )
                route_decisions.append(decision)
                pred = decision.prediction
                assert pred is not None

                resolved_tool_key = (
                    self.knowledge.resolve_tool_id_from_label(pred.predicted_label)
                    if not pred.is_uncertain
                    else None
                )
                db_tool_id = (
                    self.db.get_tool_id_by_key_or_label(resolved_tool_key, pred.predicted_label)
                    if resolved_tool_key
                    else None
                )

                pred_id = self.db.log_model_result(
                    image_filename=img_payload.filename,
                    image_path=str(saved_path),
                    image_sha256=pred.image_sha256,
                    dataset_name=pred.dataset_name,
                    architecture=pred.architecture,
                    predicted_tool_id=db_tool_id,
                    predicted_label=pred.predicted_label,
                    predicted_label_vi=pred.predicted_label_vi,
                    confidence=pred.confidence,
                    is_uncertain=pred.is_uncertain,
                    confidence_threshold=pred.confidence_threshold,
                    top_predictions=[c.to_dict() for c in pred.top_predictions],
                    inference_time_ms=pred.inference_time_ms,
                    conversation_id=conv_id,
                )
                latest_pred_id = pred_id

                attachments.append(
                    TurnAttachment(
                        filename=img_payload.filename,
                        saved_path=str(saved_path),
                        sha256=pred.image_sha256,
                        dataset_name=pred.dataset_name,
                        architecture=pred.architecture,
                        predicted_label=pred.predicted_label,
                        predicted_label_vi=pred.predicted_label_vi,
                        confidence=pred.confidence,
                        is_uncertain=pred.is_uncertain,
                        route_reason=decision.reason,
                    )
                )

                if (
                    first_confident_tool_id_str is None
                    and resolved_tool_key is not None
                    and pred.predicted_label.strip().lower() != "pebbels"
                ):
                    first_confident_tool_id_str = resolved_tool_key
                    first_confident_db_tool_id = db_tool_id
                    first_confident_title = f"Nhận diện: {pred.predicted_label_vi}"

            except Exception as exc:  # noqa: BLE001
                image_errors.append(f"{img_payload.filename}: {exc}")

        # Nếu gửi ảnh nhưng tất cả ảnh đều lỗi/sai định dạng (kể cả khi có gõ kèm câu hỏi)
        if images and not attachments and image_errors:
            err_msg = (
                "Không thể xử lý hình ảnh đã tải lên:\n"
                + "\n".join(f"- {e}" for e in image_errors)
                + "\n\nVui lòng chọn ảnh JPG, PNG, WEBP hoặc BMP rõ nét (tối thiểu 32×32 px)."
            )
            reply_obj = Reply(err_msg, "invalid_image")
            return self._persist_turn(
                conv=conv,
                sess_id=sess_id,
                display_user_text=display_user_text,
                reply_obj=reply_obj,
                attachments=[],
                route_decisions=route_decisions,
                latest_pred_id=None,
                active_db_tool_id=None,
                clear_active_tool=True,
                new_title=None,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 2. Tổng hợp câu trả lời kết hợp ML Thị giác + Intent ML (hỗ trợ đa ý định) + Kho tri thức
        if attachments:
            self._pending_intents.pop(sess_id, None)
            blocks: List[str] = []
            primary_source: Optional[str] = None
            confident_tool_count = 0
            requested_intents = self.predictor.predict_multi(clean_text) if clean_text else []
            if not requested_intents and sess_id in self._pending_intents:
                requested_intents = [self._pending_intents.pop(sess_id)]

            for att in attachments:
                ds_display = DATASET_DISPLAY_NAMES.get(att.dataset_name, att.dataset_name)
                pred = next(
                    (d.prediction for d in route_decisions if d.prediction and d.prediction.image_sha256 == att.sha256),
                    None,
                )

                if att.predicted_label.strip().lower() == "pebbels":
                    blocks.append(
                        f"⚠️ **Không nhận diện được dụng cụ cơ khí trong ảnh `{att.filename}`**\n"
                        "- Hình ảnh tải lên không giống dụng cụ cơ khí nào trong danh mục hỗ trợ (có thể là vật thể khác hoặc nền nhiễu).\n"
                        "- Vui lòng tải ảnh chụp rõ một dụng cụ cơ khí hoặc gõ trực tiếp tên dụng cụ để tôi tư vấn."
                    )
                    continue

                if att.is_uncertain:
                    top3_txt = (
                        ", ".join(f"{c.label_vi} ({c.confidence_percent:.1f}%)" for c in pred.top_predictions[:3])
                        if pred
                        else ""
                    )
                    blocks.append(
                        f"⚠️ **Chưa đủ độ tin cậy để trả lời cho ảnh `{att.filename}`**\n"
                        f"- Độ tin cậy nhận diện cao nhất: **{att.confidence * 100:.1f}%** "
                        f"(thấp hơn ngưỡng yêu cầu tối thiểu **{confidence_threshold * 100:.0f}%**, nên hệ thống không đưa ra câu trả lời tư vấn).\n"
                        f"- Mô hình kiểm tra: `{ds_display}` / `{att.architecture}` — dự đoán gần nhất: **{att.predicted_label_vi}**.\n"
                        + (f"- Ứng viên Top-3 tham khảo: {top3_txt}.\n" if top3_txt else "")
                        + "- Vui lòng chụp lại rõ nét hơn ở góc trực diện (đủ sáng, ít vật thể nền) hoặc gõ tên dụng cụ để được tư vấn chính xác."
                    )
                    continue

                tool_key = self.knowledge.resolve_tool_id_from_label(att.predicted_label)
                if not tool_key:
                    blocks.append(
                        f"⚠️ **Không nhận diện được dụng cụ phù hợp cho ảnh `{att.filename}`**\n"
                        f"- Kết quả gần nhất là `{att.predicted_label}` ({att.confidence * 100:.1f}%), hiện chưa có trong kho tri thức dụng cụ cơ khí.\n"
                        "- Vui lòng thử lại với ảnh rõ nét hơn hoặc gõ tên dụng cụ bạn cần hỏi."
                    )
                    continue

                confident_tool_count += 1
                header = (
                    f"🔧 **Kết quả nhận diện ({ds_display} · `{att.architecture}`):** "
                    f"**{att.predicted_label_vi}** (`{att.predicted_label}`) — Độ tin cậy **{att.confidence * 100:.1f}%**"
                )
                if requested_intents:
                    intent_sections: List[str] = []
                    for req_intent in requested_intents:
                        ans = self.knowledge.find_answer(tool_key, req_intent)
                        if ans:
                            heading = INTENT_TITLES_VI.get(req_intent, req_intent)
                            intent_sections.append(f"- **{heading}:** {ans.text}")
                            if not primary_source:
                                primary_source = ans.source
                    if intent_sections:
                        blocks.append(f"{header}\n\n" + "\n".join(intent_sections))
                        continue
                overview = self.knowledge.get_tool_overview(tool_key)
                blocks.append(f"{header}\n\n{overview['markdown']}")
                if not primary_source and overview["source"]:
                    primary_source = overview["source"]

            if image_errors:
                blocks.append("⚠️ *Tệp không hợp lệ:* " + "; ".join(image_errors))

            if confident_tool_count > 0:
                blocks.append(
                    "\n💬 *Bạn có thể hỏi tiếp về **công dụng**, **cách chọn**, **hướng dẫn sử dụng**, "
                    "**bảo quản** hoặc **an toàn lao động** của dụng cụ vừa nhận diện.*"
                )
            final_status = "answered" if confident_tool_count > 0 else "uncertain"
            reply_obj = Reply(
                "\n\n".join(blocks),
                final_status,
                source=primary_source,
                tool_id=first_confident_tool_id_str,
                intent=",".join(requested_intents) if requested_intents else "tong_quan",
            )
            return self._persist_turn(
                conv=conv,
                sess_id=sess_id,
                display_user_text=display_user_text,
                reply_obj=reply_obj,
                attachments=attachments,
                route_decisions=route_decisions,
                latest_pred_id=latest_pred_id,
                active_db_tool_id=first_confident_db_tool_id,
                clear_active_tool=(first_confident_db_tool_id is None),
                new_title=first_confident_title,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 3. Câu hỏi văn bản thuần túy -> Intent ML + ToolMatcher (không gọi CNN)
        route_decisions.append(self.router.route(question=clean_text, image_source=None))
        reply_obj = self.reply(clean_text, session_id=sess_id)
        db_tool_id = (
            self.db.get_tool_id_by_key_or_label(reply_obj.tool_id)
            if reply_obj.tool_id
            else None
        )
        new_title = (
            f"Tư vấn: {self.knowledge.tools.get(reply_obj.tool_id, {}).get('name', reply_obj.tool_id)}"
            if reply_obj.tool_id and str(conv.get("title") or "").strip() in {"", "Cuộc trò chuyện mới", "Phiên tư vấn MECH AI"}
            else None
        )
        return self._persist_turn(
            conv=conv,
            sess_id=sess_id,
            display_user_text=display_user_text,
            reply_obj=reply_obj,
            attachments=[],
            route_decisions=route_decisions,
            latest_pred_id=None,
            active_db_tool_id=db_tool_id,
            new_title=new_title,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def _persist_turn(
        self,
        *,
        conv: Dict[str, Any],
        sess_id: str,
        display_user_text: str,
        reply_obj: Reply,
        attachments: List[TurnAttachment],
        route_decisions: List[ModelRouteDecision],
        latest_pred_id: Optional[int],
        active_db_tool_id: Optional[int],
        clear_active_tool: bool = False,
        new_title: Optional[str],
        latency_ms: float,
    ) -> TurnResult:
        conv_id = int(conv["id"])
        user_meta = {"attachments": [a.to_dict() for a in attachments]} if attachments else []
        user_msg_id = self.db.add_chat_message(
            conversation_id=conv_id,
            role="user",
            content=display_user_text,
            sources=user_meta,
            related_prediction_id=latest_pred_id,
            latency_ms=0.0,
        )

        vision_summary = [
            {
                "filename": a.filename,
                "dataset_name": a.dataset_name,
                "architecture": a.architecture,
                "predicted_label": a.predicted_label,
                "predicted_label_vi": a.predicted_label_vi,
                "confidence": round(a.confidence * 100.0, 2),
                "is_uncertain": a.is_uncertain,
                "route_reason": a.route_reason,
            }
            for a in attachments
        ]
        assistant_meta = {
            "source": reply_obj.source,
            "sources": (
                [{"source_file": "Kho kiến thức MECH AI", "reference_url": reply_obj.source}]
                if reply_obj.source
                else []
            ),
            "vision_summary": vision_summary,
            "status": reply_obj.status,
            "intent": reply_obj.intent,
            "tool_id": reply_obj.tool_id,
        }
        assistant_msg_id = self.db.add_chat_message(
            conversation_id=conv_id,
            role="assistant",
            content=reply_obj.text,
            sources=assistant_meta,
            related_prediction_id=latest_pred_id,
            latency_ms=latency_ms,
        )

        current_title = str(conv.get("title") or "").strip()
        final_title = new_title
        if final_title is None and current_title in {"", "Cuộc trò chuyện mới", "Phiên tư vấn MECH AI"}:
            final_title = display_user_text[:44].rstrip() + ("..." if len(display_user_text) > 44 else "")

        if final_title is not None or active_db_tool_id is not None or clear_active_tool:
            self.db.update_conversation(
                conversation_id=conv_id,
                title=final_title,
                active_tool_id=active_db_tool_id,
                clear_active_tool=clear_active_tool,
                llm_provider="ml_intent_vision",
            )

        return TurnResult(
            session_id=sess_id,
            conversation_id=conv_id,
            user_message_id=user_msg_id,
            assistant_message_id=assistant_msg_id,
            user_text=display_user_text,
            reply=reply_obj,
            attachments=attachments,
            route_decisions=route_decisions,
            latency_ms=latency_ms,
        )
