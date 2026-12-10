"""
Giao diện người dùng MECH AI theo phong cách ChatGPT (thuần ML: Vision CNN + Intent ML + SQLite).
"""

from __future__ import annotations

import html
import time
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
import streamlit.components.v1 as components

from chatbot.model_router import DATASET_DISPLAY_NAMES
from chatbot.service import (
    INITIAL_GREETING_VI,
    SUGGESTED_QUESTIONS_VI,
    ChatService,
    UploadedImagePayload,
)
from frontend.auth_view import logout_user_session, open_auth_page, render_auth_page
from frontend.theme import MECH_AI_LOGO_SVG


def _auto_scroll_to_bottom() -> None:
    components.html(
        """
        <script>
        (function() {
            try {
                const doc = window.parent.document;
                const main = doc.querySelector('section.main') || doc.querySelector('[data-testid="stAppViewContainer"]');
                if (main) {
                    main.scrollTo({ top: main.scrollHeight, behavior: 'smooth' });
                }
                const anchors = doc.querySelectorAll('.mech-scroll-anchor');
                if (anchors.length > 0) {
                    anchors[anchors.length - 1].scrollIntoView({ behavior: 'smooth', block: 'end' });
                }
            } catch (e) {}
        })();
        </script>
        """,
        height=0,
    )


def render_chat_sidebar(service: ChatService) -> None:
    """Thanh bên trái: Logo + MECH AI, nút Đăng nhập/Đăng xuất, nút Trò chuyện mới và Lịch sử trò chuyện theo tài khoản."""
    st.sidebar.markdown(
        f"""
        <div class="mech-chatgpt-brand">
            {MECH_AI_LOGO_SVG}
            <div>
                <div class="mech-chatgpt-brand-title">MECH AI</div>
                <div class="mech-chatgpt-brand-sub">Trợ lý Dụng cụ Cơ khí (ML)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    current_user = st.session_state.get("current_user")
    if current_user is None:
        st.sidebar.button(
            "🔐 Đăng nhập / Đăng ký",
            key="sidebar_login_btn",
            use_container_width=True,
            type="primary",
            on_click=open_auth_page,
        )
        st.sidebar.caption("🔒 Vui lòng đăng nhập để sử dụng chatbot và lưu lịch sử trò chuyện riêng.")
        st.sidebar.markdown('<div class="mech-sidebar-section-label">LỊCH SỬ TRÒ CHUYỆN</div>', unsafe_allow_html=True)
        st.sidebar.caption("Chưa đăng nhập tài khoản.")
        return

    uid = int(current_user["id"])
    display_name = str(current_user.get("full_name") or current_user.get("username") or "Người dùng").strip()
    username = str(current_user.get("username") or "").strip()
    col_user, col_logout = st.sidebar.columns([0.64, 0.36], gap="small")
    with col_user:
        st.markdown(
            f'<div style="line-height:1.25;padding:0.2rem 0 0.45rem 0;">'
            f'<div style="font-weight:600;color:#F8FAFC;font-size:0.9rem;">👤 {html.escape(display_name)}</div>'
            f'<div style="color:#94A3B8;font-size:0.76rem;">@{html.escape(username)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_logout:
        st.button(
            "🚪 Thoát",
            key="sidebar_logout_btn",
            help="Đăng xuất tài khoản",
            use_container_width=True,
            on_click=logout_user_session,
        )

    if st.sidebar.button("➕ Trò chuyện mới", key="btn_new_chat", use_container_width=True, type="primary"):
        new_conv = service.create_new_conversation(title="Cuộc trò chuyện mới", user_id=uid)
        st.session_state["active_session_id"] = str(new_conv["session_id"])
        st.session_state["rename_target_session"] = None
        st.session_state["auth_page_open"] = False
        st.rerun()

    st.sidebar.markdown('<div class="mech-sidebar-section-label">LỊCH SỬ TRÒ CHUYỆN</div>', unsafe_allow_html=True)

    conversations = service.list_conversations_summary(limit=50, user_id=uid)
    active_sid = st.session_state.get("active_session_id")
    rename_target = st.session_state.get("rename_target_session")

    if not conversations:
        st.sidebar.caption("Chưa có lịch sử trò chuyện nào.")
        return

    for conv in conversations:
        sid = str(conv["session_id"])
        title = str(conv.get("title") or "Cuộc trò chuyện mới").strip()
        display_title = title if len(title) <= 26 else title[:24].rstrip() + "…"
        is_active = sid == active_sid

        if rename_target == sid:
            new_name = st.sidebar.text_input(
                "Tên mới",
                value=title,
                key=f"rename_input_{sid}",
                label_visibility="collapsed",
                placeholder="Nhập tên cuộc trò chuyện...",
            )
            c_save, c_cancel = st.sidebar.columns(2)
            if c_save.button("Lưu", key=f"rename_save_{sid}", use_container_width=True):
                service.rename_conversation(sid, new_name, user_id=uid)
                st.session_state["rename_target_session"] = None
                st.rerun()
            if c_cancel.button("Hủy", key=f"rename_cancel_{sid}", use_container_width=True):
                st.session_state["rename_target_session"] = None
                st.rerun()
            continue

        col_title, col_edit, col_del = st.sidebar.columns([0.72, 0.14, 0.14], gap="small")
        btn_label = f"● {display_title}" if is_active else display_title
        if col_title.button(btn_label, key=f"select_conv_{sid}", use_container_width=True, help=title, type="secondary"):
            st.session_state["active_session_id"] = sid
            st.session_state["rename_target_session"] = None
            st.session_state["auth_page_open"] = False
            st.rerun()

        if col_edit.button("✏️", key=f"edit_conv_{sid}", help="Đổi tên"):
            st.session_state["rename_target_session"] = sid
            st.rerun()

        if col_del.button("🗑️", key=f"del_conv_{sid}", help="Xóa"):
            service.delete_conversation(sid, user_id=uid)
            if st.session_state.get("rename_target_session") == sid:
                st.session_state["rename_target_session"] = None
            if is_active:
                remaining = service.list_conversations_summary(limit=1, user_id=uid)
                if remaining:
                    st.session_state["active_session_id"] = str(remaining[0]["session_id"])
                else:
                    fresh = service.create_new_conversation(user_id=uid)
                    st.session_state["active_session_id"] = str(fresh["session_id"])
            st.rerun()


def _render_user_message(msg: Dict[str, Any]) -> None:
    attachments = msg.get("attachments") or []
    content = str(msg.get("content") or "").strip()

    _, right_col = st.columns([0.22, 0.78])
    with right_col:
        if attachments:
            valid_imgs = [att for att in attachments if att.get("saved_path") and Path(att["saved_path"]).exists()]
            if valid_imgs:
                if len(valid_imgs) == 1:
                    st.markdown('<div style="display:flex;justify-content:flex-end;">', unsafe_allow_html=True)
                    st.image(valid_imgs[0]["saved_path"], caption=valid_imgs[0].get("filename", "Ảnh dụng cụ"), width=220)
                    st.markdown("</div>", unsafe_allow_html=True)
                else:
                    img_cols = st.columns(min(len(valid_imgs), 3))
                    for idx, att in enumerate(valid_imgs):
                        with img_cols[idx % len(img_cols)]:
                            st.image(att["saved_path"], caption=att.get("filename", "Ảnh dụng cụ"), width=170)
            else:
                names = ", ".join(att.get("filename", "ảnh") for att in attachments)
                st.caption(f"📎 Đã đính kèm: {names}")

        if content:
            safe_html = html.escape(content).replace("\n", "<br/>")
            st.markdown(
                f'<div class="mech-user-row"><div class="mech-user-bubble">{safe_html}</div></div>',
                unsafe_allow_html=True,
            )


def _render_assistant_message(msg: Dict[str, Any]) -> None:
    with st.chat_message("assistant", avatar="⚙️"):
        content_text = str(msg.get("content") or "")
        if msg.get("status") in ("uncertain", "invalid_image"):
            st.warning(content_text)
        else:
            st.markdown(content_text)
        source_url = msg.get("source")
        vision_summary = msg.get("vision_summary") or []
        if source_url or vision_summary:
            with st.expander("Chi tiết mô hình & Nguồn tham khảo", expanded=False):
                for v in vision_summary:
                    ds_display = DATASET_DISPLAY_NAMES.get(v.get("dataset_name"), v.get("dataset_name"))
                    st.markdown(
                        f"- **Ảnh `{v.get('filename')}`**: `{ds_display}` / `{v.get('architecture')}` → "
                        f"**{v.get('predicted_label_vi')}** (`{v.get('predicted_label')}`, độ tin cậy **{v.get('confidence', 0):.1f}%**)"
                    )
                    if v.get("route_reason"):
                        st.caption(f"  Model Router: {v['route_reason']}")
                if source_url:
                    st.markdown(f"- **Nguồn tham khảo:** {source_url}")


def _render_welcome_screen() -> str | None:
    st.markdown(
        f"""
        <div class="mech-welcome-wrap">
            <div class="mech-welcome-logo">{MECH_AI_LOGO_SVG}</div>
            <h1 class="mech-welcome-title">MECH AI</h1>
            <p class="mech-welcome-greeting">{html.escape(INITIAL_GREETING_VI)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    clicked: str | None = None
    row1 = st.columns(2, gap="medium")
    row2 = st.columns(2, gap="medium")
    slots = [row1[0], row1[1], row2[0], row2[1]]
    for idx, (label, prompt) in enumerate(SUGGESTED_QUESTIONS_VI):
        if slots[idx].button(label, key=f"welcome_sugg_{idx}", use_container_width=True):
            clicked = prompt
    return clicked


def _stream_answer_chunks(text: str):
    tokens = text.split(" ")
    step = 8
    for i in range(0, len(tokens), step):
        chunk = " ".join(tokens[i : i + step])
        if i + step < len(tokens):
            chunk += " "
        yield chunk
        time.sleep(0.008)


def render_chatgpt_workspace(service: ChatService) -> None:
    """Khu vực trò chuyện chính + kiểm soát đăng nhập trước khi sử dụng."""
    if st.session_state.get("auth_page_open", False) and st.session_state.get("current_user") is None:
        render_auth_page(service)
        return

    current_user = st.session_state.get("current_user")
    is_authenticated = current_user is not None

    # Thanh tài khoản gọn ở góc trên bên trong ứng dụng
    hdr_left, hdr_right = st.columns([0.74, 0.26])
    with hdr_left:
        if is_authenticated:
            uname = str(current_user.get("full_name") or current_user.get("username") or "")
            st.caption(f"✅ Đã đăng nhập: **{uname}** — Toàn bộ lịch sử & hình ảnh được lưu theo tài khoản của bạn.")
        else:
            st.caption("🔒 Chế độ xem trước — Vui lòng đăng nhập để bắt đầu sử dụng và lưu lịch sử hội thoại.")
    with hdr_right:
        if is_authenticated:
            st.button(
                "🚪 Đăng xuất",
                key="top_logout_btn",
                use_container_width=True,
                on_click=logout_user_session,
            )
        else:
            st.button(
                "🔐 Đăng nhập",
                key="top_login_btn",
                type="primary",
                use_container_width=True,
                on_click=open_auth_page,
            )

    if "uploader_nonce" not in st.session_state:
        st.session_state["uploader_nonce"] = 0

    if not is_authenticated:
        clicked_suggestion = _render_welcome_screen()
        st.warning(
            "Bạn cần **đăng nhập tài khoản** trước khi đặt câu hỏi hoặc tải hình ảnh dụng cụ lên MECH AI. "
            "Mỗi tài khoản sẽ lưu giữ riêng toàn bộ lịch sử trò chuyện của mình."
        )
        _, cta_col, _ = st.columns([0.28, 0.44, 0.28])
        with cta_col:
            st.button(
                "🔐 Đăng nhập / Đăng ký để sử dụng",
                key="welcome_login_cta_btn",
                type="primary",
                use_container_width=True,
                on_click=open_auth_page,
            )

        if clicked_suggestion:
            st.session_state["auth_page_open"] = True
            st.session_state["auth_notice"] = "Vui lòng đăng nhập hoặc đăng ký tài khoản để gửi câu hỏi tới MECH AI."
            st.rerun()

        with st._bottom:
            col_plus, col_input = st.columns([0.09, 0.91], gap="small")
            with col_plus:
                with st.popover("＋", help="Đăng nhập để tải ảnh dụng cụ", use_container_width=True):
                    st.warning("🔒 Vui lòng đăng nhập trước khi tải ảnh dụng cụ.")
                    st.button(
                        "🔐 Mở trang đăng nhập",
                        key="popover_login_btn",
                        type="primary",
                        use_container_width=True,
                        on_click=open_auth_page,
                    )
            with col_input:
                st.chat_input(
                    placeholder="Vui lòng đăng nhập để đặt câu hỏi và tải ảnh dụng cụ...",
                    disabled=True,
                )
        return

    uid = int(current_user["id"])
    active_sid = st.session_state.get("active_session_id")
    conv, messages, _ = service.load_conversation_messages(active_sid, user_id=uid) if active_sid else (None, [], None)
    if conv is None:
        recent = service.list_conversations_summary(limit=1, user_id=uid)
        if recent:
            active_sid = str(recent[0]["session_id"])
            st.session_state["active_session_id"] = active_sid
            conv, messages, _ = service.load_conversation_messages(active_sid, user_id=uid)
        else:
            fresh = service.create_new_conversation(user_id=uid)
            active_sid = str(fresh["session_id"])
            st.session_state["active_session_id"] = active_sid
            messages = []

    clicked_suggestion: str | None = None
    if not messages:
        clicked_suggestion = _render_welcome_screen()
    else:
        for msg in messages:
            if msg["role"] == "user":
                _render_user_message(msg)
            elif msg["role"] == "assistant":
                _render_assistant_message(msg)

    user_text = ""
    uploaded_images: List[UploadedImagePayload] = []
    send_images_now = False

    with st._bottom:
        preview_slot = st.empty()
        col_plus, col_input = st.columns([0.09, 0.91], gap="small")
        with col_plus:
            with st.popover("＋", help="Tải ảnh dụng cụ từ máy tính", use_container_width=True):
                st.caption("Chọn 1 hoặc nhiều ảnh, sau đó gõ câu hỏi vào ô chat và nhấn Enter:")
                files_val = st.file_uploader(
                    "Chọn ảnh dụng cụ",
                    type=["jpg", "jpeg", "png", "webp", "bmp"],
                    accept_multiple_files=True,
                    key=f"chat_img_uploader_{st.session_state['uploader_nonce']}",
                    label_visibility="collapsed",
                )
                if files_val:
                    st.success(f"Đã chọn **{len(files_val)}** ảnh! Nhập câu hỏi vào ô bên dưới rồi nhấn Enter.")
                    if st.button(
                        "📤 Hoặc gửi ảnh ngay (không cần gõ thêm)",
                        key=f"send_imgs_btn_{st.session_state['uploader_nonce']}",
                        use_container_width=True,
                        type="primary",
                    ):
                        send_images_now = True
        with col_input:
            chat_text_val = st.chat_input(
                placeholder="Nhập câu hỏi về dụng cụ cơ khí (hoặc gửi kèm ảnh)...",
            )

        if files_val:
            for f_obj in files_val:
                uploaded_images.append(
                    UploadedImagePayload(filename=getattr(f_obj, "name", "tool_image.png"), data=f_obj.getvalue())
                )
            with preview_slot.container():
                p_cols = st.columns([0.14, 0.72, 0.14], gap="small")
                with p_cols[0]:
                    st.image(uploaded_images[0].data, width=56)
                with p_cols[1]:
                    names_preview = ", ".join(img.filename for img in uploaded_images[:3])
                    extra = f" (+{len(uploaded_images) - 3})" if len(uploaded_images) > 3 else ""
                    st.caption(
                        f"📎 **Đã gắn {len(uploaded_images)} ảnh:** `{names_preview}{extra}` — "
                        "Hãy gõ câu hỏi ngay bên dưới rồi nhấn Enter để gửi kèm ảnh!"
                    )
                with p_cols[2]:
                    if st.button("✕ Bỏ ảnh", key=f"clear_imgs_{st.session_state['uploader_nonce']}", use_container_width=True):
                        st.session_state["uploader_nonce"] = int(st.session_state["uploader_nonce"]) + 1
                        st.rerun()

    if clicked_suggestion:
        user_text = clicked_suggestion
    elif chat_text_val:
        user_text = str(chat_text_val).strip()

    if user_text or (uploaded_images and (send_images_now or user_text)):
        display_text = user_text or "Nhận diện dụng cụ trong hình ảnh và tư vấn chi tiết."
        _, right_col = st.columns([0.22, 0.78])
        with right_col:
            if uploaded_images:
                if len(uploaded_images) == 1:
                    st.image(uploaded_images[0].data, caption=uploaded_images[0].filename, width=220)
                else:
                    img_cols = st.columns(min(len(uploaded_images), 3))
                    for idx, img in enumerate(uploaded_images):
                        with img_cols[idx % len(img_cols)]:
                            st.image(img.data, caption=img.filename, width=170)
            safe_html = html.escape(display_text).replace("\n", "<br/>")
            st.markdown(f'<div class="mech-user-row"><div class="mech-user-bubble">{safe_html}</div></div>', unsafe_allow_html=True)

        with st.chat_message("assistant", avatar="⚙️"):
            with st.spinner("MECH AI đang nhận diện và phân tích câu hỏi..."):
                turn_res = service.process_turn(
                    session_id=active_sid,
                    user_text=user_text,
                    images=uploaded_images,
                    user_id=uid,
                )
            if turn_res.reply.status in ("uncertain", "invalid_image"):
                st.warning(turn_res.reply.text)
            else:
                st.write_stream(_stream_answer_chunks(turn_res.reply.text))

        if uploaded_images:
            st.session_state["uploader_nonce"] = int(st.session_state["uploader_nonce"]) + 1

        st.session_state["scroll_to_bottom"] = True
        st.rerun()

    st.markdown('<div class="mech-scroll-anchor"></div>', unsafe_allow_html=True)
    if st.session_state.pop("scroll_to_bottom", False):
        _auto_scroll_to_bottom()
