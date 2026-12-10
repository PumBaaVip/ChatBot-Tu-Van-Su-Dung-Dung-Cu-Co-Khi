"""
Điểm khởi chạy chính của ứng dụng MECH AI (Pure ML: Vision CNN + NLP Intent ML).

Chạy cục bộ:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from chatbot.config import DATA_DIR, INTENT_MODEL_PATH, MODELS_DIR
import chatbot.config as _cfg
from chatbot.database import MechAIDatabase
from chatbot.intent_predictor import IntentPredictor
from chatbot.knowledge_repository import KnowledgeRepository
from chatbot.model_router import ModelRouter
from chatbot.service import ChatService
from chatbot.tool_matcher import ToolMatcher
from chatbot.vision_predictor import ToolPredictor
from frontend import inject_theme, render_chat_sidebar, render_chatgpt_workspace


@st.cache_resource(show_spinner="Đang khởi tạo cơ sở dữ liệu lịch sử MECH AI...")
def get_database(db_path_str: str) -> MechAIDatabase:
    return MechAIDatabase(db_path=db_path_str)


@st.cache_resource(show_spinner="Đang nạp mô hình ML nhận diện ý định & kho tri thức...")
def get_intent_components() -> tuple[KnowledgeRepository, IntentPredictor]:
    knowledge = KnowledgeRepository.load(DATA_DIR / "tools.json", DATA_DIR / "answers.json")
    if not INTENT_MODEL_PATH.is_file():
        from training.train import main as train_intent_model

        train_intent_model()
    predictor = IntentPredictor.load(INTENT_MODEL_PATH)
    return knowledge, predictor


@st.cache_resource(show_spinner="Đang khởi tạo Model Router cho 15 mô hình ML...")
def get_model_router(db_path_str: str) -> ModelRouter:
    vision = ToolPredictor(models_dir=MODELS_DIR, device="auto")
    return ModelRouter(models_dir=MODELS_DIR, db=get_database(db_path_str), predictor=vision)


def get_chat_service() -> ChatService:
    db_str = str(_cfg.DB_PATH)
    if (
        "chat_service_instance" not in st.session_state
        or str(st.session_state["chat_service_instance"].db.db_path) != db_str
    ):
        knowledge, intent_pred = get_intent_components()
        db = get_database(db_str)
        router = get_model_router(db_str)
        st.session_state["chat_service_instance"] = ChatService(
            matcher=ToolMatcher(knowledge.tools),
            predictor=intent_pred,
            knowledge=knowledge,
            router=router,
            db=db,
        )
    return st.session_state["chat_service_instance"]


def init_session_state(service: ChatService) -> None:
    st.session_state.setdefault("current_user", None)
    st.session_state.setdefault("auth_page_open", False)
    st.session_state.setdefault("auth_notice", "")
    st.session_state.setdefault("rename_target_session", None)
    st.session_state.setdefault("active_session_id", None)

    current_user = st.session_state.get("current_user")
    if current_user is not None and not st.session_state.get("active_session_id"):
        uid = int(current_user["id"])
        recent = service.list_conversations_summary(limit=1, user_id=uid)
        if recent:
            st.session_state["active_session_id"] = str(recent[0]["session_id"])
        else:
            conv = service.create_new_conversation(title="Cuộc trò chuyện mới", user_id=uid)
            st.session_state["active_session_id"] = str(conv["session_id"])


def main() -> None:
    st.set_page_config(
        page_title="MECH AI – Chatbot Tư vấn Dụng cụ Cơ khí",
        page_icon="⚙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()
    service = get_chat_service()
    init_session_state(service)

    render_chat_sidebar(service)
    render_chatgpt_workspace(service)


if __name__ == "__main__":
    main()
