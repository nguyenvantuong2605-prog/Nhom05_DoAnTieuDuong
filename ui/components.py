"""Reusable Application Shell & Dashboard UI components for MediLife ML."""
import streamlit as st

from ui.theme import svg_icon

RESEARCH_PAGES = [
    ("overview", "Tổng quan"),
    ("data", "Dữ liệu"),
    ("method", "Phương pháp"),
    ("experiment", "Thực nghiệm"),
    ("explain", "Giải thích mô hình"),
]

APP_PAGES = [
    ("predict", "Sàng lọc và dự đoán"),
]

PAGE_TITLES = {k: v for k, v in RESEARCH_PAGES + APP_PAGES}


def _set_active_page(page_key: str):
    st.session_state["nav_page"] = page_key


def render_brand_header():
    st.markdown(
        f"""
        <div class="ml-brand">
            <div class="ml-brand-mark">{svg_icon("brand", size=22, color="#FFFFFF")}</div>
            <div>
                <div class="ml-brand-title">MediLife ML</div>
                <div class="ml-brand-sub">HUIT · Nhóm 05</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_navigation(official_name: str, official_cal: str, official_tau: float, stats: dict) -> str:
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "overview"

    active = st.session_state["nav_page"]
    with st.sidebar:
        render_brand_header()

        st.markdown('<div class="ml-nav-group">NGHIÊN CỨU</div>', unsafe_allow_html=True)
        for key, label in RESEARCH_PAGES:
            st.button(
                label,
                key=f"nav_{key}",
                type="primary" if active == key else "secondary",
                on_click=_set_active_page,
                args=(key,),
                width="stretch",
            )

        st.markdown('<div class="ml-nav-group">ỨNG DỤNG</div>', unsafe_allow_html=True)
        for key, label in APP_PAGES:
            st.button(
                label,
                key=f"nav_{key}",
                type="primary" if active == key else "secondary",
                on_click=_set_active_page,
                args=(key,),
                width="stretch",
            )

        st.markdown(
            f"""
            <div class="ml-sidebar-footer">
                <strong>MediLife ML V4 UI</strong><br>
                Kết quả khóa: V3 Final<br>
                Mô hình: {official_name}<br>
                Hiệu chỉnh: {official_cal} · τ* = {official_tau:.2f}<br>
                Train / Test: {stats['train_rows']:,} / {stats['test_rows']:,}
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state["nav_page"]


def render_page_header(page_title: str, subtitle: str, scenario_options: list[str], scenario_key: str = "hdr_scenario") -> str:
    c_left, c_right = st.columns([3.0, 1.35], vertical_alignment="center")
    with c_left:
        st.markdown(
            f'<h1 class="ml-page-title">{page_title}</h1>'
            f'<p class="ml-page-sub">{subtitle}</p>',
            unsafe_allow_html=True,
        )
    with c_right:
        selected = st.selectbox(
            "Bộ dữ liệu",
            scenario_options,
            key=scenario_key,
            label_visibility="collapsed",
        )
    return selected


def render_kpi_card(label: str, value: str, sub: str, icon_name: str = "trend"):
    st.markdown(
        f"""
        <div class="ml-kpi-card">
            <div class="ml-kpi-top">
                <div class="ml-kpi-icon">{svg_icon(icon_name, size=18, color="#007F73")}</div>
            </div>
            <div class="ml-kpi-label">{label}</div>
            <div class="ml-kpi-value">{value}</div>
            <div class="ml-kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_notice_strip(html_text: str):
    st.markdown(
        f"""
        <div class="ml-notice">
            {svg_icon("info", size=16, color="#007F73")}
            <div>{html_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
