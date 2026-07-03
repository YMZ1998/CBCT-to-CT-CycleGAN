from html import escape

import streamlit as st


def configure_page(title):
    st.set_page_config(page_title=f"CBCT2CT Platform | {title}", layout="wide", initial_sidebar_state="auto")
    st.markdown(
        """
        <style>
        :root {
            --platform-bg: #f4f7fb;
            --platform-surface: #ffffff;
            --platform-surface-2: #f8fafc;
            --platform-ink: #101828;
            --platform-muted: #667085;
            --platform-faint: #98a2b3;
            --platform-border: #d7dee9;
            --platform-border-soft: #e8edf5;
            --platform-accent: #2563eb;
            --platform-accent-2: #0f9f95;
            --platform-danger: #c4320a;
            --platform-warning: #b54708;
            --platform-success: #027a48;
            --platform-shadow: 0 10px 28px rgba(16, 24, 40, 0.06);
        }
        html, body, [data-testid="stAppViewContainer"] {
            background: var(--platform-bg);
            color: var(--platform-ink);
            font-size: 17px;
        }
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 4rem;
            padding-left: 2.25rem;
            padding-right: 2.25rem;
            max-width: 1720px;
        }
        [data-testid="stSidebar"] {
            background: #0f172a;
            border-right: 1px solid rgba(255,255,255,0.08);
        }
        [data-testid="stSidebar"] * {
            color: #dbe4f0;
        }
        [data-testid="stSidebar"] a {
            border-radius: 7px;
            font-weight: 650;
            font-size: 1rem;
        }
        [data-testid="stSidebar"] a:hover {
            background: rgba(255,255,255,0.08);
        }
        h1, h2, h3 {
            letter-spacing: 0;
            color: var(--platform-ink);
        }
        h1 {
            font-size: 2.45rem !important;
            line-height: 1.15 !important;
            font-weight: 780 !important;
            margin-bottom: 0.35rem !important;
        }
        h2, h3 {
            font-weight: 740 !important;
        }
        h2 {
            font-size: 1.75rem !important;
        }
        h3 {
            font-size: 1.35rem !important;
        }
        p, label, .stMarkdown {
            color: var(--platform-ink);
            font-size: 1.02rem;
        }
        [data-testid="stCaptionContainer"] p {
            color: var(--platform-muted);
            font-size: 1rem;
        }
        div[data-testid="stMetric"] {
            background: var(--platform-surface);
            border: 1px solid var(--platform-border-soft);
            border-radius: 8px;
            padding: 20px 22px;
            box-shadow: var(--platform-shadow);
        }
        div[data-testid="stMetricLabel"] p {
            color: var(--platform-muted);
            font-size: 0.92rem;
            font-weight: 650;
        }
        div[data-testid="stMetricValue"] {
            color: var(--platform-ink);
            font-weight: 760;
            font-size: 2rem;
        }
        .stButton > button, .stDownloadButton > button, div[data-testid="stFormSubmitButton"] button {
            border-radius: 7px !important;
            border: 1px solid var(--platform-border) !important;
            font-weight: 700 !important;
            min-height: 2.85rem;
            font-size: 1.02rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        .stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] button[kind="primary"] {
            background: var(--platform-accent) !important;
            border-color: var(--platform-accent) !important;
        }
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div,
        div[data-baseweb="textarea"] > div {
            border-radius: 7px !important;
            border-color: var(--platform-border) !important;
            background: #ffffff !important;
            min-height: 2.75rem;
            font-size: 1.02rem;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--platform-border-soft);
            border-radius: 8px;
            overflow: hidden;
            box-shadow: var(--platform-shadow);
        }
        div[data-testid="stCodeBlock"] {
            border-radius: 8px;
            border: 1px solid var(--platform-border-soft);
            box-shadow: var(--platform-shadow);
        }
        .platform-panel {
            background: var(--platform-surface);
            border: 1px solid var(--platform-border-soft);
            border-radius: 8px;
            padding: 24px;
            margin: 10px 0 24px 0;
            box-shadow: var(--platform-shadow);
        }
        .platform-subtle {
            color: var(--platform-muted);
            font-size: 1rem;
        }
        .platform-header {
            border: 1px solid var(--platform-border-soft);
            background:
                linear-gradient(135deg, rgba(37, 99, 235, 0.08), rgba(15, 159, 149, 0.06)),
                var(--platform-surface);
            border-radius: 8px;
            padding: 30px 34px;
            margin: 2px 0 24px 0;
            box-shadow: var(--platform-shadow);
        }
        .platform-header-title {
            font-size: 2.55rem;
            line-height: 1.12;
            font-weight: 780;
            margin: 0 0 10px 0;
            color: var(--platform-ink);
        }
        .platform-header-caption {
            max-width: 1100px;
            font-size: 1.12rem;
            line-height: 1.58;
            color: var(--platform-muted);
        }
        .platform-section {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 20px;
            margin: 30px 0 14px 0;
        }
        .platform-section h3 {
            margin: 0;
            font-size: 1.35rem;
        }
        .platform-section p {
            margin: 6px 0 0 0;
            color: var(--platform-muted);
            font-size: 1rem;
        }
        .platform-card-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 16px;
            margin: 10px 0 24px 0;
        }
        .platform-kpi {
            position: relative;
            background: var(--platform-surface);
            border: 1px solid var(--platform-border-soft);
            border-radius: 8px;
            padding: 22px 22px 20px 22px;
            box-shadow: var(--platform-shadow);
            overflow: hidden;
            min-height: 118px;
        }
        .platform-kpi:before {
            content: "";
            position: absolute;
            left: 0;
            top: 0;
            width: 5px;
            height: 100%;
            background: var(--kpi-accent, var(--platform-accent));
        }
        .platform-kpi-label {
            color: var(--platform-muted);
            font-size: 0.86rem;
            font-weight: 760;
            text-transform: uppercase;
            letter-spacing: .04em;
            margin-bottom: 10px;
        }
        .platform-kpi-value {
            color: var(--platform-ink);
            font-size: 2.18rem;
            line-height: 1.1;
            font-weight: 800;
        }
        .platform-kpi-help {
            color: var(--platform-muted);
            font-size: 0.96rem;
            margin-top: 10px;
        }
        .platform-status {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 6px 11px;
            border-radius: 999px;
            border: 1px solid color-mix(in srgb, var(--status-color) 35%, transparent);
            background: color-mix(in srgb, var(--status-color) 10%, white);
            color: var(--status-color);
            font-size: 0.9rem;
            font-weight: 760;
        }
        .platform-status-dot {
            width: 8px;
            height: 8px;
            border-radius: 999px;
            background: var(--status-color);
        }
        .platform-callout {
            background: var(--platform-surface-2);
            border: 1px solid var(--platform-border-soft);
            border-left: 4px solid var(--platform-accent);
            border-radius: 8px;
            padding: 17px 18px;
            color: var(--platform-muted);
            margin: 10px 0 18px 0;
            font-size: 1rem;
            line-height: 1.55;
        }
        .platform-run-row {
            display: flex;
            justify-content: space-between;
            gap: 20px;
            align-items: center;
            background: var(--platform-surface);
            border: 1px solid var(--platform-border-soft);
            border-radius: 8px;
            padding: 18px 20px;
            margin-bottom: 10px;
            box-shadow: var(--platform-shadow);
        }
        .platform-run-main {
            min-width: 0;
        }
        .platform-run-title {
            font-weight: 740;
            color: var(--platform-ink);
            font-size: 1.05rem;
        }
        .platform-run-meta {
            color: var(--platform-muted);
            font-size: 0.96rem;
            overflow-wrap: anywhere;
            margin-top: 4px;
        }
        code {
            white-space: pre-wrap !important;
            font-size: 0.98rem !important;
        }
        @media (min-width: 1400px) {
            .block-container {
                padding-left: 3rem;
                padding-right: 3rem;
            }
        }
        @media (max-width: 900px) {
            html, body, [data-testid="stAppViewContainer"] {
                font-size: 17px;
            }
            [data-testid="stSidebar"] {
                width: 12.25rem !important;
                min-width: 12.25rem !important;
                max-width: 12.25rem !important;
            }
            [data-testid="stSidebarContent"] {
                width: 12.25rem !important;
            }
            [data-testid="stSidebarHeader"],
            [data-testid="stSidebarNav"],
            [data-testid="stSidebarNavItems"],
            [data-testid="stSidebarNavLinkContainer"],
            [data-testid="stSidebarNavLink"],
            [data-testid="stSidebarUserContent"] {
                width: 9.75rem !important;
            }
            .block-container {
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }
            .platform-header {
                padding: 24px 22px;
            }
            .platform-header-title {
                font-size: 2.15rem;
            }
            .platform-card-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title, caption):
    title = escape(str(title))
    caption = escape(str(caption))
    st.markdown(
        (
            '<div class="platform-header">'
            f'<div class="platform-header-title">{title}</div>'
            f'<div class="platform-header-caption">{caption}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def section_header(title, caption=None):
    title = escape(str(title))
    caption_html = f"<p>{escape(str(caption))}</p>" if caption else ""
    st.markdown(
        f'<div class="platform-section"><div><h3>{title}</h3>{caption_html}</div></div>',
        unsafe_allow_html=True,
    )


def metric_cards(items):
    cards = []
    for item in items:
        accent = escape(str(item.get("accent", "#2563eb")))
        label = escape(str(item["label"]))
        value = escape(str(item["value"]))
        help_text = escape(str(item.get("help", "")))
        cards.append(
            (
                f'<div class="platform-kpi" style="--kpi-accent:{accent}">'
                f'<div class="platform-kpi-label">{label}</div>'
                f'<div class="platform-kpi-value">{value}</div>'
                f'<div class="platform-kpi-help">{help_text}</div>'
                "</div>"
            )
        )
    st.markdown(f'<div class="platform-card-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def callout(text):
    st.markdown(f'<div class="platform-callout">{escape(str(text))}</div>', unsafe_allow_html=True)


def run_row(title, meta, status=None):
    title = escape(str(title))
    meta = escape(str(meta))
    badge = status_badge(status) if status else ""
    st.markdown(
        (
            '<div class="platform-run-row">'
            '<div class="platform-run-main">'
            f'<div class="platform-run-title">{title}</div>'
            f'<div class="platform-run-meta">{meta}</div>'
            "</div>"
            f"<div>{badge}</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def status_badge(status):
    colors = {
        "running": "#027a48",
        "starting": "#175cd3",
        "completed": "#344054",
        "failed": "#b42318",
        "stopping": "#b54708",
        "stopped": "#667085",
    }
    color = colors.get(status, "#667085")
    status = escape(str(status or "unknown"))
    return (
        f"<span class='platform-status' style='--status-color:{color}'>"
        f"<span class='platform-status-dot'></span>{status}</span>"
    )
