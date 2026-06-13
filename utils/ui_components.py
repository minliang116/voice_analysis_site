"""Reusable Streamlit UI components for the research dashboard."""

from __future__ import annotations

from typing import Iterable

import streamlit as st


def apply_dashboard_style() -> None:
    """Apply a restrained research-dashboard style."""

    st.markdown(
        """
        <style>
        .stApp {
            background: #f7f8fb;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1280px;
        }
        [data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid #e5e7eb;
        }
        .title-card {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 22px 24px;
            margin-bottom: 18px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .title-card h1 {
            font-size: 1.65rem;
            margin: 0 0 6px 0;
            letter-spacing: 0;
        }
        .title-card p {
            color: #4b5563;
            margin: 0;
            line-height: 1.65;
        }
        .info-card {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 16px 18px;
            margin-bottom: 14px;
        }
        .info-card h3 {
            font-size: 1.05rem;
            margin: 0 0 10px 0;
        }
        .small-muted {
            color: #6b7280;
            font-size: 0.92rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def title_card(title: str, subtitle: str) -> None:
    """Render the page title card."""

    st.markdown(
        f"""
        <div class="title-card">
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def info_card(title: str, lines: Iterable[str]) -> None:
    """Render a simple information card."""

    body = "".join(f"<p>{line}</p>" for line in lines)
    st.markdown(
        f"""
        <div class="info-card">
          <h3>{title}</h3>
          {body}
        </div>
        """,
        unsafe_allow_html=True,
    )


def graph_explanation_card(title: str, text: str) -> None:
    """Render the explanation under each graph."""

    st.info(f"{title}: {text}")


def feedback_card(beginner_messages: list[str], research_messages: list[str]) -> None:
    """Render beginner and research feedback."""

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.subheader("初心者向け説明")
            for message in beginner_messages:
                st.write(f"- {message}")
    with col2:
        with st.container(border=True):
            st.subheader("研究用コメント")
            for message in research_messages:
                st.write(f"- {message}")
