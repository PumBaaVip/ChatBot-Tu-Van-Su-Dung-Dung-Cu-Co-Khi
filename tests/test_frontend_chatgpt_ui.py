"""
Kiểm thử giao diện Streamlit ChatGPT-like (streamlit_app.py + frontend/chat_view.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import chatbot.config as cfg
from chatbot.service import INITIAL_GREETING_VI

APP_PATH = str(ROOT_DIR / "streamlit_app.py")


@pytest.fixture()
def isolated_app_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    test_db = tmp_path / "ui_pure_ml.db"
    monkeypatch.setattr(cfg, "DB_PATH", test_db)
    st.cache_resource.clear()
    yield test_db
    st.cache_resource.clear()


def test_streamlit_chatgpt_layout_hides_admin_and_shows_greeting(isolated_app_db: Path) -> None:
    del isolated_app_db
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    assert not at.exception, f"App raised exception: {at.exception}"
    assert len(at.sidebar.radio) == 0

    all_md = " ".join(m.value for m in at.markdown)
    assert INITIAL_GREETING_VI in all_md
    for forbidden in ("Đánh giá mô hình", "Thư viện dụng cụ", "Thông tin hệ thống", "OPENAI_API_KEY"):
        assert forbidden not in all_md

    # Vào thẳng ứng dụng nhưng bắt buộc đăng nhập mới được sử dụng
    assert at.session_state["current_user"] is None
    assert len(at.chat_input) == 1 and at.chat_input[0].disabled is True
    assert any(b.key == "top_login_btn" for b in at.button)

    # Nhấn câu hỏi gợi ý khi chưa đăng nhập sẽ mở trang đăng nhập/đăng ký
    next(b for b in at.button if b.key == "welcome_sugg_0").click().run()
    assert not at.exception
    assert at.session_state["auth_page_open"] is True
    assert any(b.key == "login_submit_btn" for b in at.button)
    assert any(b.key == "register_submit_btn" for b in at.button)


def test_streamlit_chat_history_new_rename_delete_flow(isolated_app_db: Path) -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.run()
    assert not at.exception

    # Mở trang đăng nhập từ nút bên trong ứng dụng và đăng ký tài khoản User A
    next(b for b in at.button if b.key == "top_login_btn").click().run()
    next(ti for ti in at.text_input if ti.key == "reg_username_input").set_value("user_a").run()
    next(ti for ti in at.text_input if ti.key == "reg_fullname_input").set_value("Nguyễn Văn A").run()
    next(ti for ti in at.text_input if ti.key == "reg_password_input").set_value("matkhau123").run()
    next(ti for ti in at.text_input if ti.key == "reg_confirm_input").set_value("matkhau123").run()
    next(b for b in at.button if b.key == "register_submit_btn").click().run()
    assert not at.exception
    assert at.session_state["current_user"]["username"] == "user_a"
    assert at.chat_input[0].disabled is False

    # User A trò chuyện và lưu dữ liệu riêng
    at.chat_input[0].set_value("Mỏ lết dùng để làm gì?").run()
    assert not at.exception

    first_sid = at.session_state["active_session_id"]
    from chatbot.database import MechAIDatabase

    db = MechAIDatabase(isolated_app_db)
    conv = db.get_conversation_by_session(first_sid)
    assert conv is not None and conv["user_id"] == at.session_state["current_user"]["id"]
    msgs = db.list_chat_messages(int(conv["id"]))
    assert len(msgs) == 2
    assert "Mỏ lết" in msgs[1]["content"]

    # Tạo cuộc trò chuyện thứ 2 cho User A
    new_btn = next(b for b in at.sidebar.button if "Trò chuyện mới" in b.label)
    new_btn.click().run()
    assert not at.exception
    second_sid = at.session_state["active_session_id"]
    assert second_sid != first_sid

    # Đổi tên cuộc trò chuyện đầu tiên của User A
    next(b for b in at.sidebar.button if b.key == f"select_conv_{first_sid}").click().run()
    assert at.session_state["active_session_id"] == first_sid

    next(b for b in at.sidebar.button if b.key == f"edit_conv_{first_sid}").click().run()
    next(ti for ti in at.sidebar.text_input if ti.key == f"rename_input_{first_sid}").set_value("Tư vấn mỏ lết ML").run()
    next(b for b in at.sidebar.button if b.key == f"rename_save_{first_sid}").click().run()
    assert db.get_conversation_by_session(first_sid)["title"] == "Tư vấn mỏ lết ML"

    # Đăng xuất User A -> không còn thấy lịch sử của User A
    next(b for b in at.button if b.key == "top_logout_btn").click().run()
    assert at.session_state["current_user"] is None
    assert at.chat_input[0].disabled is True
    assert not any(b.key == f"select_conv_{first_sid}" for b in at.sidebar.button)

    # Đăng ký User B -> dữ liệu tách biệt hoàn toàn khỏi User A
    next(b for b in at.button if b.key == "top_login_btn").click().run()
    next(ti for ti in at.text_input if ti.key == "reg_username_input").set_value("user_b").run()
    next(ti for ti in at.text_input if ti.key == "reg_password_input").set_value("matkhau456").run()
    next(ti for ti in at.text_input if ti.key == "reg_confirm_input").set_value("matkhau456").run()
    next(b for b in at.button if b.key == "register_submit_btn").click().run()
    assert at.session_state["current_user"]["username"] == "user_b"
    assert not any(b.key == f"select_conv_{first_sid}" for b in at.sidebar.button)

    # Đăng xuất User B và đăng nhập lại User A -> toàn bộ dữ liệu đã lưu của User A vẫn còn
    next(b for b in at.button if b.key == "top_logout_btn").click().run()
    next(b for b in at.button if b.key == "top_login_btn").click().run()
    next(ti for ti in at.text_input if ti.key == "login_username_input").set_value("user_a").run()
    next(ti for ti in at.text_input if ti.key == "login_password_input").set_value("matkhau123").run()
    next(b for b in at.button if b.key == "login_submit_btn").click().run()
    assert not at.exception
    assert at.session_state["current_user"]["username"] == "user_a"
    assert any(b.key == f"select_conv_{first_sid}" for b in at.sidebar.button)

    # Xác nhận xóa cuộc trò chuyện vẫn hoạt động bình thường
    next(b for b in at.sidebar.button if b.key == f"del_conv_{first_sid}").click().run()
    assert db.get_conversation_by_session(first_sid) is None
