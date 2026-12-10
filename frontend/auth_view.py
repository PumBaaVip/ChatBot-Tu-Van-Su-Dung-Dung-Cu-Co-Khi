"""Trang Đăng nhập & Đăng ký tài khoản cho MECH AI."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from chatbot.service import ChatService
from frontend.theme import MECH_AI_LOGO_SVG


def activate_user_session(service: ChatService, user: Dict[str, Any]) -> None:
    """Kích hoạt phiên làm việc cho tài khoản vừa đăng nhập và khôi phục lịch sử hội thoại."""
    uid = int(user["id"])
    st.session_state["current_user"] = user
    st.session_state["auth_page_open"] = False
    st.session_state["rename_target_session"] = None
    st.session_state["auth_notice"] = ""
    st.session_state["auth_error"] = ""
    st.session_state["uploader_nonce"] = int(st.session_state.get("uploader_nonce", 0)) + 1

    recent = service.list_conversations_summary(limit=1, user_id=uid)
    if recent:
        st.session_state["active_session_id"] = str(recent[0]["session_id"])
    else:
        fresh = service.create_new_conversation(title="Cuộc trò chuyện mới", user_id=uid)
        st.session_state["active_session_id"] = str(fresh["session_id"])


def logout_user_session() -> None:
    """Đăng xuất tài khoản hiện tại và xóa ngữ cảnh phiên trên trình duyệt (dữ liệu DB vẫn được giữ nguyên)."""
    st.session_state["current_user"] = None
    st.session_state["active_session_id"] = None
    st.session_state["rename_target_session"] = None
    st.session_state["auth_page_open"] = False
    st.session_state["auth_notice"] = ""
    st.session_state["auth_error"] = ""
    st.session_state["uploader_nonce"] = int(st.session_state.get("uploader_nonce", 0)) + 1


def open_auth_page(notice: str = "") -> None:
    """Mở trang Đăng nhập / Đăng ký."""
    st.session_state["auth_page_open"] = True
    st.session_state["auth_notice"] = notice
    st.session_state["auth_error"] = ""


def close_auth_page() -> None:
    """Quay lại giao diện chính của ứng dụng."""
    st.session_state["auth_page_open"] = False
    st.session_state["auth_notice"] = ""
    st.session_state["auth_error"] = ""


def _handle_login_submit(service: ChatService) -> None:
    username = str(st.session_state.get("login_username_input") or "")
    password = str(st.session_state.get("login_password_input") or "")
    try:
        user = service.login_account(username, password)
    except ValueError as exc:
        st.session_state["auth_error"] = str(exc)
        return
    activate_user_session(service, user)


def _handle_register_submit(service: ChatService) -> None:
    username = str(st.session_state.get("reg_username_input") or "")
    full_name = str(st.session_state.get("reg_fullname_input") or "")
    password = str(st.session_state.get("reg_password_input") or "")
    confirm = str(st.session_state.get("reg_confirm_input") or "")
    if password != confirm:
        st.session_state["auth_error"] = "Mật khẩu xác nhận không khớp. Vui lòng kiểm tra lại."
        return
    try:
        user = service.register_account(username=username, password=password, full_name=full_name)
    except ValueError as exc:
        st.session_state["auth_error"] = str(exc)
        return
    activate_user_session(service, user)


def render_auth_page(service: ChatService) -> None:
    """Hiển thị trang Đăng nhập & Đăng ký tài khoản ngay bên trong ứng dụng MECH AI."""
    top_left, top_right = st.columns([0.75, 0.25])
    with top_left:
        st.caption("Tài khoản MECH AI — Lưu trữ riêng lịch sử trò chuyện và hình ảnh của bạn")
    with top_right:
        st.button(
            "← Quay lại ứng dụng",
            key="btn_back_from_auth",
            use_container_width=True,
            on_click=close_auth_page,
        )

    _, center_col, _ = st.columns([0.18, 0.64, 0.18])
    with center_col:
        st.markdown(
            f"""
            <div style="text-align:center; padding: 0.75rem 0 0.5rem 0;">
                <div class="mech-welcome-logo" style="margin: 0 auto 0.5rem auto;">{MECH_AI_LOGO_SVG}</div>
                <h2 style="margin: 0;">Đăng nhập MECH AI</h2>
                <p style="color: #6b7280; margin-top: 0.35rem;">
                    Đăng nhập hoặc đăng ký tài khoản để sử dụng chatbot và lưu lại toàn bộ dữ liệu tư vấn của bạn.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        notice = st.session_state.get("auth_notice")
        if notice:
            st.info(notice)
        err = st.session_state.get("auth_error")
        if err:
            st.error(err)

        tab_login, tab_register = st.tabs(["🔐 Đăng nhập", "📝 Đăng ký tài khoản"])

        with tab_login:
            st.text_input(
                "Tên đăng nhập",
                key="login_username_input",
                placeholder="Ví dụ: khanh_nguyen",
            )
            st.text_input(
                "Mật khẩu",
                type="password",
                key="login_password_input",
                placeholder="Nhập mật khẩu...",
            )
            st.button(
                "Đăng nhập",
                key="login_submit_btn",
                type="primary",
                use_container_width=True,
                on_click=_handle_login_submit,
                args=(service,),
            )

        with tab_register:
            st.text_input(
                "Tên đăng nhập (không dấu, 3-32 ký tự)",
                key="reg_username_input",
                placeholder="Ví dụ: nguyenvana",
            )
            st.text_input(
                "Họ và tên hiển thị (tùy chọn)",
                key="reg_fullname_input",
                placeholder="Ví dụ: Nguyễn Văn A",
            )
            st.text_input(
                "Mật khẩu (tối thiểu 6 ký tự)",
                type="password",
                key="reg_password_input",
                placeholder="Nhập mật khẩu...",
            )
            st.text_input(
                "Nhập lại mật khẩu",
                type="password",
                key="reg_confirm_input",
                placeholder="Xác nhận mật khẩu...",
            )
            st.button(
                "Tạo tài khoản & Đăng nhập",
                key="register_submit_btn",
                type="primary",
                use_container_width=True,
                on_click=_handle_register_submit,
                args=(service,),
            )
