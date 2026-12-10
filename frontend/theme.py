"""Giao diện CSS tối giản phong cách ChatGPT và SVG Logo cho MECH AI."""

from __future__ import annotations

import streamlit as st

MECH_AI_LOGO_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="44" height="44" fill="none">
  <defs>
    <linearGradient id="mechGrad" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#2563EB"/>
      <stop offset="100%" stop-color="#0284C7"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="60" height="60" rx="14" fill="#0F172A" stroke="#38BDF8" stroke-width="2"/>
  <path d="M32 14L35.2 18.2L40.3 16.9L41.4 22.1L46.5 23.5L45.1 28.6L49.4 32L45.1 35.4L46.5 40.5L41.4 41.9L40.3 47.1L35.2 45.8L32 50L28.8 45.8L23.7 47.1L22.6 41.9L17.5 40.5L18.9 35.4L14.6 32L18.9 28.6L17.5 23.5L22.6 22.1L23.7 16.9L28.8 18.2L32 14Z"
        stroke="url(#mechGrad)" stroke-width="2.5" stroke-linejoin="round" fill="#1E293B"/>
  <circle cx="32" cy="32" r="7.5" stroke="#38BDF8" stroke-width="2.5" fill="#0A192F"/>
  <circle cx="32" cy="32" r="2.8" fill="#38BDF8"/>
</svg>
""".strip()

CHATGPT_CSS = """
<style>
    .stApp {
        background-color: #FFFFFF !important;
        color: #0F172A;
    }
    .block-container {
        padding-top: 3.4rem;
        padding-bottom: 6rem;
        max-width: 860px;
    }

    /* Thanh bên trái tối giản phong cách ChatGPT */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0A192F 0%, #112240 100%);
        border-right: 1px solid #1E3A5F;
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] .stButton button,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
        background-color: rgba(30, 41, 59, 0.55) !important;
        color: #E2E8F0 !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 8px !important;
        padding: 0.35rem 0.45rem !important;
        text-align: left !important;
        justify-content: flex-start !important;
        font-size: 0.86rem !important;
        min-height: 2.15rem !important;
    }
    section[data-testid="stSidebar"] .stButton button:hover,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
        background-color: rgba(51, 65, 85, 0.85) !important;
        border-color: rgba(56, 189, 248, 0.45) !important;
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] .stButton button[kind="primary"],
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: 1px solid #3B82F6 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        justify-content: center !important;
        padding: 0.5rem 0.85rem !important;
    }
    section[data-testid="stSidebar"] .stButton button[kind="primary"]:hover,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover {
        background-color: #1D4ED8 !important;
        border-color: #60A5FA !important;
    }

    .mech-chatgpt-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 0.35rem 0.25rem 0.85rem 0.25rem;
        margin-bottom: 0.35rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.2);
    }
    .mech-chatgpt-brand-title {
        font-size: 1.15rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        color: #FFFFFF;
        line-height: 1.1;
    }
    .mech-chatgpt-brand-sub {
        font-size: 0.72rem;
        color: #94A3B8;
        margin-top: 2px;
    }
    .mech-sidebar-section-label {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin: 0.9rem 0 0.45rem 0.15rem;
    }

    /* Màn hình chào giữa màn hình */
    .mech-welcome-wrap {
        text-align: center;
        margin: 3.5rem auto 1.75rem auto;
        max-width: 660px;
        padding: 0 1rem;
    }
    .mech-welcome-logo {
        display: inline-flex;
        justify-content: center;
        align-items: center;
        margin-bottom: 0.8rem;
    }
    .mech-welcome-title {
        font-size: 1.9rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0 0 0.65rem 0;
        letter-spacing: -0.02em;
    }
    .mech-welcome-greeting {
        font-size: 1.03rem;
        line-height: 1.6;
        color: #334155;
        margin: 0 auto;
    }

    /* Bong bóng tin nhắn người dùng bên phải */
    .mech-user-row {
        display: flex;
        justify-content: flex-end;
        width: 100%;
        margin: 0.25rem 0 0.75rem 0;
    }
    .mech-user-bubble {
        background-color: #F1F5F9;
        color: #0F172A;
        border: 1px solid #E2E8F0;
        border-radius: 18px 18px 4px 18px;
        padding: 0.72rem 1.05rem;
        font-size: 0.97rem;
        line-height: 1.55;
        max-width: 100%;
        word-wrap: break-word;
    }

    [data-testid="stChatMessage"] {
        background-color: transparent !important;
        padding: 0.35rem 0 !important;
    }

    /* Khung nhập liệu duy nhất ở đáy màn hình */
    [data-testid="stBottomBlockContainer"] {
        background: linear-gradient(180deg, rgba(255,255,255,0) 0%, #FFFFFF 22%) !important;
        padding-top: 0.75rem !important;
        padding-bottom: 1rem !important;
        max-width: 860px;
        margin: 0 auto;
    }
    [data-testid="stBottomBlockContainer"] [data-testid="stPopover"] > button {
        border-radius: 999px !important;
        border: 1px solid #CBD5E1 !important;
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        font-size: 1.25rem !important;
        font-weight: 700 !important;
        min-height: 2.85rem !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06) !important;
    }
    [data-testid="stBottomBlockContainer"] [data-testid="stPopover"] > button:hover {
        background-color: #EFF6FF !important;
        border-color: #2563EB !important;
        color: #1D4ED8 !important;
    }
    [data-testid="stChatInput"] {
        border-radius: 24px !important;
        border: 1px solid #CBD5E1 !important;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08) !important;
        background-color: #FFFFFF !important;
        padding: 0.2rem 0.35rem !important;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
            padding-top: 1.2rem !important;
        }
        .mech-welcome-wrap {
            margin: 1.5rem auto 1.1rem auto;
        }
        .mech-welcome-title {
            font-size: 1.5rem;
        }
        .mech-welcome-greeting {
            font-size: 0.95rem;
        }
    }
</style>
""".strip()


def inject_theme() -> None:
    st.markdown(CHATGPT_CSS, unsafe_allow_html=True)
