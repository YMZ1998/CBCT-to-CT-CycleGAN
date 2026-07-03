from html import escape

import streamlit as st


APP_VERSION = "1.0"

NAV_ITEMS = [
    ("Home", "工作台", "app.py"),
    ("Datasets", "数据管理", "pages/01_Datasets.py"),
    ("Experiments", "训练配置", "pages/02_Experiments.py"),
    ("Monitor", "运行监控", "pages/03_Monitor.py"),
    ("Artifacts", "模型产物", "pages/04_Artifacts.py"),
    ("Compare", "影像对比", "pages/05_Compare.py"),
]


def _svg_icon(name, class_name="platform-nav-icon"):
    icons = {
        "home": '<path d="M3 10.5 12 3l9 7.5"></path><path d="M5 9.5V21h5v-6h4v6h5V9.5"></path>',
        "database": '<ellipse cx="12" cy="5" rx="8" ry="3"></ellipse><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5"></path><path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"></path>',
        "activity": '<path d="M4 13h4l2-6 4 12 2-6h4"></path>',
        "monitor": '<rect x="3" y="4" width="18" height="12" rx="2"></rect><path d="M8 21h8"></path><path d="M12 16v5"></path>',
        "archive": '<path d="M4 7h16"></path><path d="M5 7l1 14h12l1-14"></path><path d="M8 7V3h8v4"></path><path d="M10 12h4"></path>',
        "layers": '<path d="M12 3 4 7l8 4 8-4-8-4Z"></path><path d="m4 12 8 4 8-4"></path><path d="m4 17 8 4 8-4"></path>',
        "bell": '<path d="M18 8a6 6 0 0 0-12 0c0 7-3 7-3 9h18c0-2-3-2-3-9"></path><path d="M10 21h4"></path>',
        "help": '<circle cx="12" cy="12" r="9"></circle><path d="M9.5 9a2.8 2.8 0 0 1 5.2 1.4c0 2-2.7 2.2-2.7 4"></path><path d="M12 18h.01"></path>',
        "user": '<circle cx="12" cy="7.5" r="3.5"></circle><path d="M5 21a7 7 0 0 1 14 0"></path>',
        "check": '<circle cx="12" cy="12" r="9"></circle><path d="m8 12 2.6 2.6L16.5 9"></path>',
    }
    body = icons.get(name, icons["home"])
    return f'<svg class="{class_name}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">{body}</svg>'


def configure_page(title):
    st.set_page_config(page_title=f"RT-AI Platform | {title}", layout="wide", initial_sidebar_state="expanded")
    st.markdown(
        """
        <style>
        :root {
            --platform-bg: #eef4fa;
            --platform-main: #f7fbff;
            --platform-surface: #ffffff;
            --platform-surface-2: #f8fbff;
            --platform-top: #07192d;
            --platform-ink: #122036;
            --platform-muted: #667589;
            --platform-faint: #92a0b1;
            --platform-border: #d7e2ee;
            --platform-border-soft: #e3edf7;
            --platform-accent: #075aaa;
            --platform-accent-soft: #dfefff;
            --platform-accent-2: #0f9f95;
            --platform-danger: #b42318;
            --platform-warning: #b54708;
            --platform-success: #17864b;
            --platform-shadow: 0 18px 40px rgba(27, 52, 82, 0.10);
        }
        html,
        body,
        [data-testid="stAppViewContainer"] {
            background: var(--platform-bg) !important;
            color: var(--platform-ink) !important;
            font-size: 17px;
        }
        .block-container {
            max-width: none;
            width: 100%;
            padding: 0.65rem 0.75rem 2rem 0.75rem;
        }
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"],
        #MainMenu,
        footer {
            display: none !important;
        }
        [data-testid="stSidebar"] {
            background: #fbfdff !important;
            border-right: 1px solid var(--platform-border) !important;
            box-shadow: 12px 0 34px rgba(25, 50, 82, 0.08);
        }
        [data-testid="stSidebarHeader"],
        [data-testid="stLogoSpacer"],
        [data-testid="stSidebarNav"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stExpandSidebarButton"] {
            display: none !important;
        }
        [data-testid="stSidebar"] * {
            color: var(--platform-ink) !important;
        }
        h1, h2, h3, p, label, .stMarkdown {
            color: var(--platform-ink) !important;
            letter-spacing: 0 !important;
        }
        h1 {
            font-size: 2rem !important;
            line-height: 1.15 !important;
            font-weight: 820 !important;
            margin-bottom: 0.35rem !important;
        }
        h2 {
            font-size: 1.5rem !important;
            font-weight: 800 !important;
        }
        h3 {
            font-size: 1.18rem !important;
            font-weight: 800 !important;
        }
        p, label, .stMarkdown {
            font-size: 1rem;
        }
        [data-testid="stCaptionContainer"] p,
        div[data-testid="stMarkdownContainer"] p {
            color: var(--platform-muted) !important;
        }
        .platform-sidebar-menu {
            padding: 0 0.82rem;
            margin-top: -26px;
        }
        .platform-brand {
            margin: 0 -0.82rem 1.35rem -0.82rem;
            height: 76px;
            padding: 14px 18px;
            background: var(--platform-top);
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .platform-logo-mark {
            width: 43px;
            height: 43px;
            border-radius: 999px;
            background: linear-gradient(135deg, #2aa8ff 0%, #0d64d8 72%);
            position: relative;
            box-shadow: 0 8px 18px rgba(23, 111, 221, 0.32);
            flex: 0 0 43px;
        }
        .platform-logo-mark:before,
        .platform-logo-mark:after {
            content: "";
            position: absolute;
            left: 8px;
            right: 8px;
            height: 3px;
            background: rgba(2, 16, 32, 0.82);
            transform: rotate(-34deg);
            border-radius: 999px;
        }
        .platform-logo-mark:before {
            top: 17px;
        }
        .platform-logo-mark:after {
            top: 25px;
        }
        .platform-brand-name {
            color: #ffffff !important;
            font-size: 1.3rem;
            line-height: 1;
            font-weight: 820;
        }
        .platform-brand-sub {
            color: #d8e7fb !important;
            font-size: 0.7rem;
            letter-spacing: .13em;
            font-weight: 700;
            margin-top: 4px;
        }
        .platform-sidebar-title {
            font-size: 0.8rem;
            color: #7c8897 !important;
            letter-spacing: .04em;
            font-weight: 800;
            margin: 0 0 0.9rem 0.25rem;
        }
        .platform-nav-item {
            display: flex;
            align-items: center;
            gap: 12px;
            text-decoration: none !important;
            color: #17273d !important;
            font-size: 0.96rem;
            font-weight: 760;
            padding: 0.72rem 0.82rem;
            border-radius: 8px;
            margin-bottom: 0.48rem;
        }
        .platform-nav-item.active,
        .platform-nav-item:hover {
            background: var(--platform-accent-soft);
            color: var(--platform-accent) !important;
        }
        .platform-nav-icon {
            width: 22px;
            height: 22px;
            color: currentColor;
            flex: 0 0 22px;
        }
        [data-testid="stSidebar"] div[data-testid="stPageLink"] {
            padding: 0 0.82rem;
            margin-bottom: 0.48rem;
        }
        [data-testid="stSidebar"] div[data-testid="stPageLink"] a {
            min-height: 45px;
            border-radius: 8px;
            padding: 0.72rem 0.82rem;
            text-decoration: none !important;
            color: #17273d !important;
            font-size: 0.96rem;
            font-weight: 760;
        }
        [data-testid="stSidebar"] div[data-testid="stPageLink"] a:hover,
        [data-testid="stSidebar"] div[data-testid="stPageLink"] a[aria-current="page"] {
            background: var(--platform-accent-soft);
            color: var(--platform-accent) !important;
        }
        [data-testid="stSidebar"] div[data-testid="stPageLink"] p {
            font-size: 0.96rem !important;
            font-weight: 760 !important;
            color: inherit !important;
        }
        .platform-sidebar-foot {
            border-top: 1px solid var(--platform-border);
            margin-top: 1.25rem;
            padding-top: 1rem;
            color: var(--platform-muted);
            font-size: 0.82rem;
            line-height: 1.5;
        }
        div[data-testid="stElementContainer"]:has(.platform-topbar) {
            margin-top: -34px !important;
        }
        .platform-topbar {
            height: 60px;
            background: var(--platform-top);
            color: #ffffff;
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 24px;
            margin: -0.65rem -0.75rem 0.82rem -0.75rem;
            box-shadow: 0 12px 26px rgba(3, 18, 35, 0.18);
        }
        .platform-product {
            color: #ffffff !important;
            font-size: 1.25rem;
            line-height: 1;
            font-weight: 780;
        }
        .platform-top-actions {
            display: flex;
            align-items: center;
            gap: 20px;
            color: #ffffff;
            font-size: 0.9rem;
            font-weight: 760;
        }
        .platform-version {
            color: #e8f2ff;
            background: rgba(73, 126, 190, 0.28);
            border: 1px solid rgba(142, 182, 226, 0.18);
            border-radius: 6px;
            padding: 0.42rem 0.86rem;
            font-size: 0.9rem;
            font-weight: 760;
        }
        .platform-top-icon {
            color: #f1f7ff;
            width: 22px;
            height: 22px;
            flex: 0 0 22px;
        }
        .platform-user {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .platform-user-dot {
            width: 30px;
            height: 30px;
            border-radius: 999px;
            background: #f6f9ff;
            color: var(--platform-accent);
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }
        .platform-user-svg {
            width: 18px;
            height: 18px;
        }
        .platform-header {
            border: 1px solid var(--platform-border);
            background: var(--platform-surface);
            border-radius: 8px;
            padding: 22px 28px;
            margin: 0 0 16px 0;
            box-shadow: var(--platform-shadow);
        }
        .platform-header-title {
            font-size: 1.85rem;
            line-height: 1.15;
            font-weight: 840;
            margin: 0 0 8px 0;
            color: var(--platform-ink);
        }
        .platform-header-caption {
            max-width: 1120px;
            font-size: 1rem;
            line-height: 1.55;
            color: var(--platform-muted);
        }
        .platform-section {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 20px;
            margin: 24px 0 12px 0;
        }
        .platform-section h3 {
            margin: 0;
            font-size: 1.18rem !important;
        }
        .platform-section p {
            margin: 5px 0 0 0;
            color: var(--platform-muted) !important;
            font-size: 0.95rem;
        }
        .platform-panel {
            background: var(--platform-surface);
            border: 1px solid var(--platform-border);
            border-radius: 8px;
            padding: 18px 20px;
            margin: 8px 0 18px 0;
            box-shadow: var(--platform-shadow);
        }
        .platform-subtle {
            color: var(--platform-muted);
            font-size: 0.96rem;
        }
        .platform-card-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 14px;
            margin: 8px 0 18px 0;
        }
        .platform-kpi {
            position: relative;
            background: var(--platform-surface);
            border: 1px solid var(--platform-border);
            border-radius: 8px;
            padding: 18px 20px 17px 20px;
            box-shadow: var(--platform-shadow);
            overflow: hidden;
            min-height: 108px;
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
            font-size: 0.82rem;
            font-weight: 780;
            text-transform: uppercase;
            margin-bottom: 9px;
        }
        .platform-kpi-value {
            color: var(--platform-ink);
            font-size: 1.82rem;
            line-height: 1.1;
            font-weight: 860;
            overflow-wrap: anywhere;
        }
        .platform-kpi-help {
            color: var(--platform-muted);
            font-size: 0.9rem;
            margin-top: 8px;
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
            font-size: 0.88rem;
            font-weight: 780;
        }
        .platform-status-dot {
            width: 8px;
            height: 8px;
            border-radius: 999px;
            background: var(--status-color);
        }
        .platform-callout {
            background: var(--platform-surface-2);
            border: 1px solid var(--platform-border);
            border-left: 4px solid var(--platform-accent);
            border-radius: 8px;
            padding: 15px 16px;
            color: var(--platform-muted);
            margin: 8px 0 16px 0;
            font-size: 0.96rem;
            line-height: 1.5;
        }
        .platform-detail-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 1px;
            overflow: hidden;
            border: 1px solid var(--platform-border);
            border-radius: 8px;
            background: var(--platform-border);
            box-shadow: var(--platform-shadow);
            margin: 8px 0 18px 0;
        }
        .platform-detail {
            background: #ffffff;
            padding: 15px 17px;
            min-height: 76px;
        }
        .platform-detail-label {
            color: var(--platform-muted);
            font-size: 0.82rem;
            font-weight: 760;
            margin-bottom: 7px;
        }
        .platform-detail-value {
            color: var(--platform-ink);
            font-size: 1rem;
            font-weight: 820;
            overflow-wrap: anywhere;
        }
        .platform-action-strip {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            background: #ffffff;
            border: 1px solid var(--platform-border);
            border-radius: 8px;
            padding: 14px 16px;
            box-shadow: var(--platform-shadow);
            margin: 8px 0 18px 0;
        }
        .platform-action-title {
            color: var(--platform-ink);
            font-weight: 820;
            font-size: 1rem;
        }
        .platform-action-caption {
            color: var(--platform-muted);
            font-size: 0.9rem;
            margin-top: 4px;
        }
        .platform-run-row {
            display: flex;
            justify-content: space-between;
            gap: 20px;
            align-items: center;
            background: var(--platform-surface);
            border: 1px solid var(--platform-border);
            border-radius: 8px;
            padding: 16px 18px;
            margin-bottom: 10px;
            box-shadow: var(--platform-shadow);
        }
        .platform-run-main {
            min-width: 0;
        }
        .platform-run-title {
            font-weight: 780;
            color: var(--platform-ink);
            font-size: 1rem;
        }
        .platform-run-meta {
            color: var(--platform-muted);
            font-size: 0.9rem;
            overflow-wrap: anywhere;
            margin-top: 4px;
        }
        div[data-testid="stMetric"] {
            background: var(--platform-surface);
            border: 1px solid var(--platform-border);
            border-radius: 8px;
            padding: 17px 18px;
            box-shadow: var(--platform-shadow);
        }
        div[data-testid="stMetricLabel"] p {
            color: var(--platform-muted) !important;
            font-size: 0.86rem;
            font-weight: 760;
        }
        div[data-testid="stMetricValue"] {
            color: var(--platform-ink);
            font-weight: 820;
            font-size: 1.72rem;
        }
        .stButton > button,
        .stDownloadButton > button,
        div[data-testid="stFormSubmitButton"] button {
            border-radius: 7px !important;
            border: 1px solid var(--platform-border) !important;
            background: #ffffff !important;
            color: var(--platform-accent) !important;
            font-weight: 760 !important;
            min-height: 2.7rem;
            font-size: 0.98rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        .stButton > button[kind="primary"],
        div[data-testid="stFormSubmitButton"] button[kind="primary"] {
            background: var(--platform-accent) !important;
            border-color: var(--platform-accent) !important;
            color: #ffffff !important;
        }
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div,
        div[data-baseweb="textarea"] > div {
            border-radius: 7px !important;
            border-color: var(--platform-border) !important;
            background: #ffffff !important;
            min-height: 2.6rem;
            font-size: 0.98rem;
        }
        input, textarea, [data-baseweb="select"] span {
            color: var(--platform-ink) !important;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--platform-border);
            border-radius: 8px;
            overflow: hidden;
            box-shadow: var(--platform-shadow);
        }
        div[data-testid="stCodeBlock"] {
            border-radius: 8px;
            border: 1px solid var(--platform-border);
            box-shadow: var(--platform-shadow);
        }
        .stTabs [data-baseweb="tab"] {
            color: var(--platform-accent);
            font-weight: 700;
        }
        .stExpander {
            border-color: var(--platform-border) !important;
            border-radius: 8px !important;
            box-shadow: var(--platform-shadow);
            background: #ffffff !important;
        }
        code {
            white-space: pre-wrap !important;
            font-size: 0.92rem !important;
        }
        div[data-testid="stHorizontalBlock"] {
            gap: 0.75rem !important;
        }
        @media (min-width: 1600px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }
        }
        @media (max-width: 1100px) {
            .platform-topbar {
                padding: 0 16px;
            }
            .platform-product {
                font-size: 1.05rem;
            }
            .platform-user span:not(.platform-user-dot) {
                display: none;
            }
            .platform-header {
                padding: 18px;
            }
            .platform-card-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 760px) {
            .block-container {
                padding-left: 0.6rem;
                padding-right: 0.6rem;
            }
            .platform-card-grid {
                grid-template-columns: 1fr;
            }
            .platform-run-row {
                align-items: flex-start;
                flex-direction: column;
            }
            .platform-action-strip {
                align-items: flex-start;
                flex-direction: column;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_shell(active, product="RT-AI Image Engine", section="训练平台"):
    active = str(active)
    st.sidebar.markdown(
        """
        <div class="platform-sidebar-menu">
            <div class="platform-brand">
                <div class="platform-logo-mark"></div>
                <div>
                    <div class="platform-brand-name">RT-AI</div>
                    <div class="platform-brand-sub">IMAGE ENGINE</div>
                </div>
            </div>
            <div class="platform-sidebar-title">产品工作流</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for key, label, page in NAV_ITEMS:
        st.sidebar.page_link(page, label=label)
    st.sidebar.markdown(
        """
        <div class="platform-sidebar-menu">
            <div class="platform-sidebar-foot">
                MIR 本地运行环境<br/>
                训练产物隔离管理
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="platform-topbar">
            <div class="platform-product">{escape(product)}&nbsp;&nbsp;|&nbsp;&nbsp;{escape(section)}</div>
            <div class="platform-top-actions">
                <div class="platform-version">{APP_VERSION}</div>
                {_svg_icon("bell", "platform-top-icon")}
                {_svg_icon("help", "platform-top-icon")}
                <div class="platform-user">
                    <span class="platform-user-dot">{_svg_icon("user", "platform-user-svg")}</span>
                    <span>系统管理员</span>
                </div>
            </div>
        </div>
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
        accent = escape(str(item.get("accent", "#075aaa")))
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


def detail_grid(items):
    cells = []
    for label, value in items:
        cells.append(
            (
                '<div class="platform-detail">'
                f'<div class="platform-detail-label">{escape(str(label))}</div>'
                f'<div class="platform-detail-value">{escape(str(value))}</div>'
                '</div>'
            )
        )
    st.markdown(f'<div class="platform-detail-grid">{"".join(cells)}</div>', unsafe_allow_html=True)


def action_strip(title, caption):
    st.markdown(
        (
            '<div class="platform-action-strip">'
            '<div>'
            f'<div class="platform-action-title">{escape(str(title))}</div>'
            f'<div class="platform-action-caption">{escape(str(caption))}</div>'
            '</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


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
        "running": "#17864b",
        "starting": "#075aaa",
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
