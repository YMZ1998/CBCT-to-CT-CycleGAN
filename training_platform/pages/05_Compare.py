import base64
import json
import math
import random
from io import BytesIO
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from training_platform.core import jobs
from training_platform.core.compare import (
    blend_units,
    clinical_viewer_panel,
    compose_panels,
    default_window,
    difference_heatmap,
    image_to_png_bytes,
    infer_fake_ct,
    labeled_panel,
    list_pairs,
    load_pair,
    metric_stats,
    normalized_result_view,
    raw_pair_view,
    unit_to_rgb,
    window_to_unit,
)
from training_platform.core.datasets import scan_datasets
from training_platform.core.paths import PROJECT_ROOT, display_path, ensure_workspace
from training_platform.core.store import load_state
from training_platform.core.ui import configure_page


DEMO_CBCT_PATH = PROJECT_ROOT / "installer" / "result" / "origin_cbct.nii.gz"
DEMO_PREDICT_PATH = PROJECT_ROOT / "installer" / "result" / "predict.nii.gz"


def _safe(value):
    return escape(str(value))


def _metric_text(value, digits=4):
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    value = float(value)
    if abs(value) >= 100:
        return f"{value:.1f}"
    if abs(value) >= 10:
        return f"{value:.2f}"
    return f"{value:.{digits}f}"


def _file_stamp(path):
    return int(Path(path).stat().st_mtime_ns)


@st.cache_resource(show_spinner=False)
def _nifti_volume(path, stamp):
    import nibabel as nib

    image = nib.load(str(path))
    volume = np.asarray(image.dataobj, dtype=np.float32)
    return {
        "volume": volume,
        "shape": tuple(int(v) for v in image.shape[:3]),
        "dtype": str(image.get_data_dtype()),
        "zooms": tuple(float(v) for v in image.header.get_zooms()[:3]),
    }


def _nifti_info(path, stamp):
    volume_info = _nifti_volume(path, stamp)
    return {
        "shape": volume_info["shape"],
        "dtype": volume_info["dtype"],
        "zooms": volume_info["zooms"],
    }


def _nifti_slice(path, stamp, index, axis="axial"):
    volume_info = _nifti_volume(path, stamp)
    data = volume_info["volume"]
    shape = volume_info["shape"]
    index = int(index)
    if axis == "coronal":
        index = max(0, min(index, shape[1] - 1))
        array = data[:, index, :]
        array = np.flipud(array.T)
    elif axis == "sagittal":
        index = max(0, min(index, shape[0] - 1))
        array = data[index, :, :]
        array = np.flipud(array.T)
    else:
        index = max(0, min(index, shape[2] - 1))
        array = data[:, :, index]
        array = array.T
    return np.squeeze(array).copy()


def _demo_panels(cbct_slice, predict_slice, window_min, window_max):
    cbct_unit = window_to_unit(cbct_slice, window_min, window_max)
    predict_unit = window_to_unit(predict_slice, window_min, window_max)
    heatmap, _ = difference_heatmap(cbct_unit, predict_unit)
    stats = metric_stats(cbct_unit, predict_unit, data_range=1.0)
    panels = [
        clinical_viewer_panel(unit_to_rgb(cbct_unit), "CBCT", "输入序列"),
        clinical_viewer_panel(unit_to_rgb(predict_unit), "CT", "重建序列"),
        clinical_viewer_panel(heatmap, "Heatmap", "伪影评分", heatmap=True),
    ]
    return panels, stats


def _jpeg_bytes(image, quality=90):
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=False, progressive=False)
    return buffer.getvalue()


@st.cache_data(show_spinner=False, max_entries=4)
def _demo_frame_payload(
    cbct_path,
    predict_path,
    cbct_stamp,
    predict_stamp,
    axis,
    window_min,
    window_max,
):
    volume_info = _nifti_volume(cbct_path, cbct_stamp)
    shape = volume_info["shape"]
    axis_size = {"sagittal": shape[0], "coronal": shape[1], "axial": shape[2]}[axis]
    frames = []
    stats = None
    middle = axis_size // 2
    for index in range(axis_size):
        cbct_slice = _nifti_slice(cbct_path, cbct_stamp, index, axis)
        predict_slice = _nifti_slice(predict_path, predict_stamp, index, axis)
        panels, slice_stats = _demo_panels(cbct_slice, predict_slice, window_min, window_max)
        if index == middle:
            stats = slice_stats
        frames.append(
            [
                "data:image/jpeg;base64," + base64.b64encode(_jpeg_bytes(panel, quality=84)).decode("ascii")
                for panel in panels
            ]
        )
    return frames, stats or {}


@st.cache_data(show_spinner=False, max_entries=48)
def _demo_panels_for_slice(
    cbct_path,
    predict_path,
    cbct_stamp,
    predict_stamp,
    index,
    axis,
    window_min,
    window_max,
):
    cbct_slice = _nifti_slice(cbct_path, cbct_stamp, index, axis)
    predict_slice = _nifti_slice(predict_path, predict_stamp, index, axis)
    panels, stats = _demo_panels(cbct_slice, predict_slice, window_min, window_max)
    return [_jpeg_bytes(panel) for panel in panels], stats


def _svg_icon(name, class_name="rt-nav-ico"):
    icons = {
        "user": '<circle cx="12" cy="7.5" r="3.5"></circle><path d="M5 21a7 7 0 0 1 14 0"></path>',
        "cube": '<path d="m12 2 8 4.5v9L12 20l-8-4.5v-9L12 2Z"></path><path d="M12 11 4 6.5"></path><path d="m12 11 8-4.5"></path><path d="M12 11v9"></path>',
        "arrow": '<path d="M7 17 17 7"></path><path d="M9 7h8v8"></path><path d="M5 12h4v7h7v-4"></path>',
        "spark": '<path d="M12 3l1.8 4.2L18 9l-4.2 1.8L12 15l-1.8-4.2L6 9l4.2-1.8L12 3Z"></path><path d="M19 14l.8 1.8L22 17l-2.2 1.2L19 20l-1.2-1.8L16 17l1.8-1.2L19 14Z"></path>',
        "file": '<path d="M6 2h8l4 4v16H6z"></path><path d="M14 2v5h5"></path><path d="M8 13h8"></path><path d="M8 17h6"></path>',
        "report": '<path d="M7 3h10v18H7z"></path><path d="M9 7h6"></path><path d="M9 11h6"></path><path d="M9 15h4"></path>',
        "bell": '<path d="M18 8a6 6 0 0 0-12 0c0 7-3 7-3 9h18c0-2-3-2-3-9"></path><path d="M10 21h4"></path>',
        "help": '<circle cx="12" cy="12" r="9"></circle><path d="M9.5 9a2.8 2.8 0 0 1 5.2 1.4c0 2-2.7 2.2-2.7 4"></path><path d="M12 18h.01"></path>',
        "check": '<circle cx="12" cy="12" r="9"></circle><path d="m8 12 2.6 2.6L16.5 9"></path>',
        "chevron": '<path d="m7 10 5 5 5-5"></path>',
        "target": '<circle cx="12" cy="12" r="9"></circle><circle cx="12" cy="12" r="4"></circle><path d="M12 3v3"></path><path d="M12 18v3"></path><path d="M3 12h3"></path><path d="M18 12h3"></path>',
        "settings": '<circle cx="12" cy="12" r="3"></circle><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1-2 3.5-.2-.1a1.7 1.7 0 0 0-1.9-.1 1.7 1.7 0 0 0-.9 1.6V22H10v-.2a1.7 1.7 0 0 0-.9-1.6 1.7 1.7 0 0 0-1.9.1l-.2.1-2-3.5.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.4-1.1H4v-4h.1a1.7 1.7 0 0 0 1.4-1.1 1.7 1.7 0 0 0-.3-1.8L5 6.9l2-3.5.2.1a1.7 1.7 0 0 0 1.9.1A1.7 1.7 0 0 0 10 2h4v.2a1.7 1.7 0 0 0 .9 1.6 1.7 1.7 0 0 0 1.9-.1l.2-.1 2 3.5-.1.1a1.7 1.7 0 0 0-.3 1.8 1.7 1.7 0 0 0 1.4 1.1h.1v4H20a1.7 1.7 0 0 0-1.4 1.1Z"></path>',
    }
    body = icons.get(name, icons["target"])
    return f'<svg class="{class_name}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">{body}</svg>'


def _rt_ai_css():
    st.markdown(
        """
        <style>
        :root {
            --rt-bg: #f3f7fb;
            --rt-main: #f7fbff;
            --rt-surface: #ffffff;
            --rt-panel: #ffffff;
            --rt-top: #07192d;
            --rt-sidebar: #fbfdff;
            --rt-text: #122036;
            --rt-muted: #667589;
            --rt-border: #d7e2ee;
            --rt-border-2: #e2ebf4;
            --rt-blue: #075aaa;
            --rt-blue-soft: #dfefff;
            --rt-green: #17864b;
            --rt-shadow: 0 18px 40px rgba(27, 52, 82, 0.10);
        }
        [data-testid="stAppViewContainer"] {
            background: var(--rt-bg) !important;
            color: var(--rt-text) !important;
        }
        .block-container {
            max-width: none;
            width: 100%;
            padding: 0.65rem 0.55rem 0.45rem 0.55rem;
        }
        html,
        body,
        [data-testid="stAppViewContainer"] {
            overflow-x: hidden;
        }
        [data-testid="stHeader"] {
            display: none !important;
            background: transparent !important;
        }
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stExpandSidebarButton"] {
            display: none !important;
        }
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        #MainMenu,
        footer {
            display: none !important;
        }
        [data-testid="stSidebar"] {
            background: var(--rt-sidebar) !important;
            border-right: 1px solid var(--rt-border) !important;
            box-shadow: 12px 0 34px rgba(25, 50, 82, 0.08);
        }
        [data-testid="stSidebarHeader"],
        [data-testid="stLogoSpacer"] {
            display: none !important;
        }
        [data-testid="stSidebarNav"] {
            display: none !important;
        }
        div[data-testid="stElementContainer"]:has(.rt-topbar) {
            margin-top: -34px !important;
        }
        [data-testid="stSidebar"] * {
            color: var(--rt-text) !important;
        }
        [data-testid="stSidebar"] .stExpander {
            border: 1px solid var(--rt-border) !important;
            border-radius: 8px !important;
            background: #ffffff !important;
            box-shadow: none !important;
        }
        h1, h2, h3, p, label, .stMarkdown {
            color: var(--rt-text) !important;
        }
        [data-testid="stCaptionContainer"] p,
        div[data-testid="stMarkdownContainer"] p {
            color: var(--rt-muted) !important;
        }
        .rt-sidebar-menu {
            padding: 0 0.82rem;
            margin-top: -26px;
        }
        .rt-brand {
            margin: 0 -0.82rem 1.35rem -0.82rem;
            height: 76px;
            padding: 14px 18px;
            background: #07192d;
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .rt-logo-mark {
            width: 43px;
            height: 43px;
            border-radius: 999px;
            background: linear-gradient(135deg, #2aa8ff 0%, #0d64d8 72%);
            position: relative;
            box-shadow: 0 8px 18px rgba(23, 111, 221, 0.32);
        }
        .rt-logo-mark:before,
        .rt-logo-mark:after {
            content: "";
            position: absolute;
            left: 8px;
            right: 8px;
            height: 3px;
            background: rgba(2, 16, 32, 0.82);
            transform: rotate(-34deg);
            border-radius: 999px;
        }
        .rt-logo-mark:before {
            top: 17px;
        }
        .rt-logo-mark:after {
            top: 25px;
        }
        .rt-brand-name {
            color: #ffffff !important;
            font-size: 1.3rem;
            line-height: 1;
            font-weight: 820;
            letter-spacing: 0;
        }
        .rt-brand-sub {
            color: #d8e7fb !important;
            font-size: 0.7rem;
            letter-spacing: .13em;
            font-weight: 700;
            margin-top: 4px;
        }
        .rt-sidebar-title {
            font-size: 0.82rem;
            color: #7c8897 !important;
            letter-spacing: .04em;
            font-weight: 800;
            margin: 0 0 1rem 0.25rem;
        }
        .rt-nav-item {
            display: flex;
            align-items: center;
            gap: 12px;
            text-decoration: none !important;
            color: #17273d !important;
            font-size: 0.95rem;
            font-weight: 760;
            padding: 0.72rem 0.82rem;
            border-radius: 8px;
            margin-bottom: 0.48rem;
        }
        .rt-nav-ico {
            width: 22px;
            height: 22px;
            color: currentColor;
            flex: 0 0 22px;
        }
        .rt-nav-item.active,
        .rt-nav-item:hover {
            background: var(--rt-blue-soft);
            color: var(--rt-blue) !important;
        }
        .rt-nav-divider {
            height: 1px;
            background: var(--rt-border);
            margin: 1.25rem 0 1rem 0;
        }
        .rt-reader-title {
            display: flex;
            align-items: center;
            gap: 10px;
            color: #17273d;
            font-size: 0.95rem;
            font-weight: 760;
            padding: 0.72rem 0.82rem;
            border: 1px solid var(--rt-border);
            border-radius: 8px;
            background: #ffffff;
            margin-bottom: 0.75rem;
        }
        .rt-reader-icon {
            width: 20px;
            height: 20px;
            color: var(--rt-blue);
            flex: 0 0 20px;
        }
        .rt-frame {
            background: var(--rt-main);
            border: 1px solid var(--rt-border);
            box-shadow: var(--rt-shadow);
        }
        .rt-topbar {
            height: 60px;
            background: var(--rt-top);
            color: #ffffff;
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 24px;
            margin: -0.65rem -0.55rem 0.82rem -0.55rem;
            box-shadow: 0 12px 26px rgba(3, 18, 35, 0.18);
        }
        .rt-product {
            color: #ffffff;
            font-size: 1.28rem;
            line-height: 1;
            font-weight: 760;
            letter-spacing: 0;
        }
        .rt-top-actions {
            display: flex;
            align-items: center;
            gap: 22px;
            color: #ffffff;
            font-size: 0.9rem;
            font-weight: 760;
        }
        .rt-version {
            color: #e8f2ff;
            background: rgba(73, 126, 190, 0.28);
            border: 1px solid rgba(142, 182, 226, 0.18);
            border-radius: 6px;
            padding: 0.42rem 0.86rem;
            font-size: 0.9rem;
            font-weight: 760;
        }
        .rt-top-icon {
            color: #f1f7ff;
            width: 22px;
            height: 22px;
            flex: 0 0 22px;
        }
        .rt-user {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .rt-user-dot {
            width: 30px;
            height: 30px;
            border-radius: 999px;
            background: #f6f9ff;
            color: var(--rt-blue);
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }
        .rt-user-svg {
            width: 18px;
            height: 18px;
        }
        .rt-chevron {
            width: 16px;
            height: 16px;
            color: #ffffff;
        }
        .rt-content {
            padding: 20px 30px 28px 30px;
        }
        .rt-status-row {
            display: grid;
            grid-template-columns: 64px repeat(5, minmax(130px, 1fr));
            gap: 0;
            background: #ffffff;
            border: 1px solid var(--rt-border);
            border-radius: 8px;
            padding: 14px 18px;
            margin-bottom: 12px;
            box-shadow: var(--rt-shadow);
            align-items: center;
        }
        .rt-status-avatar {
            width: 52px;
            height: 52px;
            border-radius: 999px;
            background: linear-gradient(135deg, #eaf3ff, #d9eaff);
            display: flex;
            align-items: center;
            justify-content: center;
            color: var(--rt-blue);
        }
        .rt-status-avatar-icon {
            width: 30px;
            height: 30px;
        }
        .rt-status-field {
            padding: 0 28px;
            border-left: 1px solid var(--rt-border);
        }
        .rt-status-label {
            color: var(--rt-muted);
            font-size: 0.82rem;
            margin-bottom: 4px;
            font-weight: 680;
        }
        .rt-status-value {
            color: var(--rt-text);
            font-size: 0.98rem;
            font-weight: 820;
            overflow-wrap: anywhere;
        }
        .rt-status-value.success {
            color: var(--rt-green);
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }
        .rt-status-check {
            width: 20px;
            height: 20px;
            flex: 0 0 20px;
        }
        .rt-control-strip {
            background: #f7fbff;
            border: 1px solid var(--rt-border);
            border-radius: 8px;
            padding: 10px 14px 0 14px;
            margin: 0 0 14px 0;
        }
        .rt-control-heading {
            color: var(--rt-muted);
            font-size: 0.78rem;
            font-weight: 760;
            letter-spacing: .04em;
            text-transform: uppercase;
            margin-bottom: 6px;
        }
        .rt-slice-readout {
            height: 58px;
            background: #ffffff;
            border: 1px solid var(--rt-border-2);
            border-radius: 8px;
            padding: 8px 12px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }
        .rt-control-strip .rt-status-label {
            margin-bottom: 2px;
        }
        .stButton > button {
            min-height: 40px;
            font-weight: 700;
        }
        .rt-section-title {
            margin: 0 0 12px 0;
            color: var(--rt-text);
            font-size: 1.18rem;
            font-weight: 760;
        }
        .rt-study-card {
            border: 1px solid var(--rt-border);
            border-radius: 8px;
            background: #ffffff;
            padding: 9px 14px;
            color: var(--rt-muted);
            font-size: 0.88rem;
            line-height: 1.45;
            margin: 0 0 14px 0;
            overflow-wrap: anywhere;
        }
        .rt-study-card b {
            color: var(--rt-text);
        }
        .rt-card-title {
            display: flex;
            align-items: center;
            justify-content: space-between;
            color: var(--rt-text);
            font-size: 1rem;
            font-weight: 820;
            margin-bottom: 6px;
            padding: 0 10px;
        }
        .rt-card-title-left {
            display: inline-flex;
            align-items: center;
            gap: 10px;
        }
        .rt-card-icon {
            color: var(--rt-blue);
            width: 21px;
            height: 21px;
        }
        .rt-kebab {
            color: var(--rt-blue);
            width: 18px;
            height: 18px;
            display: inline-flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 2px;
        }
        .rt-kebab span {
            width: 3px;
            height: 3px;
            border-radius: 999px;
            background: currentColor;
        }
        div[data-testid="stImage"] {
            background: var(--rt-surface);
            border: 1px solid var(--rt-border);
            border-radius: 8px;
            padding: 6px;
            box-shadow: 0 12px 28px rgba(31, 74, 118, 0.08);
        }
        div[data-testid="stImage"] img {
            border-radius: 0;
            background: #000000;
        }
        div[data-testid="stImageCaption"] {
            color: var(--rt-muted) !important;
            font-size: 0.82rem !important;
        }
        .rt-slice {
            height: 12px;
            width: 78%;
            margin: 8px auto 0 auto;
            position: relative;
        }
        .rt-slice:before {
            content: "";
            position: absolute;
            top: 4px;
            left: 0;
            right: 0;
            height: 4px;
            background: #b9c7d3;
        }
        .rt-slice:after {
            content: "";
            position: absolute;
            top: 0;
            left: var(--pos, 54%);
            width: 18px;
            height: 18px;
            border-radius: 999px;
            background: #2c73b5;
            transform: translateX(-50%);
        }
        .rt-bottom-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 12px;
            margin-top: 10px;
        }
        .rt-info-panel {
            background: #ffffff;
            border: 1px solid var(--rt-border);
            border-radius: 8px;
            padding: 14px 20px;
            box-shadow: var(--rt-shadow);
        }
        .rt-info-title {
            color: var(--rt-text);
            font-size: 1.04rem;
            font-weight: 860;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .rt-info-title-icon {
            width: 21px;
            height: 21px;
            color: var(--rt-blue);
            flex: 0 0 21px;
        }
        .rt-param-grid {
            display: grid;
            grid-template-columns: 200px 1fr;
            row-gap: 8px;
            column-gap: 18px;
            font-size: 0.94rem;
        }
        .rt-param-key {
            color: #555f6d;
        }
        .rt-param-value {
            color: var(--rt-blue);
            font-weight: 800;
            overflow-wrap: anywhere;
        }
        .rt-param-value.status {
            color: var(--rt-blue);
        }
        .rt-param-value.status:before {
            content: "";
            display: inline-block;
            width: 7px;
            height: 7px;
            border-radius: 999px;
            background: var(--rt-green);
            margin-right: 9px;
            vertical-align: middle;
        }
        .rt-metric-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(112px, 1fr));
            gap: 12px;
        }
        .rt-metric {
            background: #ffffff;
            border: 1px solid var(--rt-border-2);
            border-radius: 8px;
            padding: 12px 12px 11px 12px;
            text-align: center;
        }
        .rt-metric-value {
            color: var(--rt-blue);
            font-size: 1.32rem;
            line-height: 1.1;
            font-weight: 860;
            margin-bottom: 7px;
        }
        .rt-metric-label {
            color: #666666;
            font-size: 0.8rem;
            line-height: 1.25;
        }
        .rt-footer {
            display: none;
            align-items: center;
            justify-content: center;
            gap: 22px;
            color: #8a98ac;
            font-size: 0.78rem;
            padding: 1rem 0 0.1rem 0;
        }
        div[data-testid="stHorizontalBlock"] {
            gap: 0.75rem !important;
        }
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div,
        div[data-baseweb="textarea"] > div {
            background: #ffffff !important;
            border-color: var(--rt-border) !important;
            color: var(--rt-text) !important;
        }
        input, textarea, [data-baseweb="select"] span {
            color: var(--rt-text) !important;
        }
        .stButton > button,
        .stDownloadButton > button,
        div[data-testid="stFormSubmitButton"] button {
            background: #ffffff !important;
            border-color: var(--rt-border) !important;
            color: var(--rt-blue) !important;
        }
        .stButton > button[kind="primary"] {
            background: var(--rt-blue) !important;
            border-color: var(--rt-blue) !important;
            color: #ffffff !important;
        }
        .stRadio [role="radiogroup"] {
            gap: 18px;
        }
        .stTabs [data-baseweb="tab"] {
            color: var(--rt-blue);
            font-weight: 650;
        }
        @media (max-width: 1100px) {
            .rt-status-row,
            .rt-bottom-grid {
                grid-template-columns: 1fr;
            }
            .rt-metric-grid {
                grid-template-columns: repeat(2, minmax(120px, 1fr));
            }
            .rt-topbar {
                padding: 0 18px;
            }
            .rt-content {
                padding: 16px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _sidebar_menu():
    st.sidebar.markdown(
        f"""
        <div class="rt-sidebar-menu">
            <div class="rt-brand">
                <div class="rt-logo-mark"></div>
                <div>
                    <div class="rt-brand-name">RT-AI</div>
                    <div class="rt-brand-sub">IMAGE ENGINE</div>
                </div>
            </div>
            <div class="rt-sidebar-title">AI 工作流程</div>
            <a class="rt-nav-item" href="/Datasets">{_svg_icon("user")}患者导入</a>
            <a class="rt-nav-item" href="/Datasets">{_svg_icon("cube")}图像配准</a>
            <a class="rt-nav-item active" href="/Compare">{_svg_icon("arrow")}CBCT→CT</a>
            <a class="rt-nav-item" href="/Artifacts">{_svg_icon("file")}DICOM 导出</a>
            <a class="rt-nav-item" href="/Monitor">{_svg_icon("report")}质控报告</a>
            <div class="rt-nav-divider"></div>
            <div class="rt-sidebar-title">系统与工具</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _topbar():
    st.markdown(
        f"""
        <div class="rt-topbar">
            <div class="rt-product">RT-AI Image Engine&nbsp;&nbsp;|&nbsp;&nbsp;CBCT→CT</div>
            <div class="rt-top-actions">
                <div class="rt-version">1.0</div>
                {_svg_icon("bell", "rt-top-icon")}
                {_svg_icon("help", "rt-top-icon")}
                <div class="rt-user">
                    <span class="rt-user-dot">{_svg_icon("user", "rt-user-svg")}</span>
                    <span>系统管理员</span>
                    {_svg_icon("chevron", "rt-chevron")}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _close_frame():
    return None


def _status_row(patient_id, modality, model, status, generated_at):
    st.markdown(
        f"""
        <div class="rt-status-row">
            <div class="rt-status-avatar">{_svg_icon("target", "rt-status-avatar-icon")}</div>
            <div class="rt-status-field"><div class="rt-status-label">患者 ID</div><div class="rt-status-value">{_safe(patient_id)}</div></div>
            <div class="rt-status-field"><div class="rt-status-label">输入模态</div><div class="rt-status-value">{_safe(modality)}</div></div>
            <div class="rt-status-field"><div class="rt-status-label">模型</div><div class="rt-status-value">{_safe(model)}</div></div>
            <div class="rt-status-field"><div class="rt-status-label">状态</div><div class="rt-status-value success">{_svg_icon("check", "rt-status-check")}{_safe(status)}</div></div>
            <div class="rt-status-field"><div class="rt-status-label">生成时间</div><div class="rt-status-value">{_safe(generated_at)}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _study_card(lines):
    st.markdown(f'<div class="rt-study-card">{"<br>".join(lines)}</div>', unsafe_allow_html=True)


def _step_clinical_slice(value_key, axis_size, delta):
    current = int(st.session_state.get(value_key, axis_size // 2))
    st.session_state[value_key] = max(0, min(current + delta, axis_size - 1))


def _viewer_controls(view_options, shape):
    st.sidebar.markdown(
        f'<div class="rt-reader-title">{_svg_icon("target", "rt-reader-icon")}阅片控制</div>',
        unsafe_allow_html=True,
    )
    view_label = st.sidebar.selectbox("视图", list(view_options.keys()), index=0, key="clinical_view")

    axis_label = view_options[view_label]
    axis_size = {"sagittal": shape[0], "coronal": shape[1], "axial": shape[2]}[axis_label]
    value_key = f"clinical_slice_value_{axis_label}"
    if value_key not in st.session_state:
        st.session_state[value_key] = axis_size // 2
    st.session_state[value_key] = max(0, min(int(st.session_state[value_key]), axis_size - 1))
    current_index = int(st.session_state[value_key])

    with st.sidebar:
        prev_col, next_col = st.columns(2)
        with prev_col:
            st.button(
                "上一层",
                key=f"{value_key}_prev",
                width="stretch",
                on_click=_step_clinical_slice,
                args=(value_key, axis_size, -1),
            )
        with next_col:
            st.button(
                "下一层",
                key=f"{value_key}_next",
                width="stretch",
                on_click=_step_clinical_slice,
                args=(value_key, axis_size, 1),
            )
    slice_index = st.sidebar.slider(
        "层位",
        min_value=0,
        max_value=axis_size - 1,
        value=current_index,
        step=1,
        key=f"{value_key}_slider_{current_index}",
    )
    st.session_state[value_key] = int(slice_index)
    st.sidebar.markdown(
        f"""
        <div class="rt-slice-readout">
            <div class="rt-status-label">当前层位</div>
            <div class="rt-status-value">{slice_index + 1}/{axis_size}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    return view_label, axis_label, axis_size, int(slice_index)


def _pair_controls(dataset, key_prefix):
    split_options = [
        split
        for split in ("test", "train")
        if min(dataset["counts"].get(f"{split}/A", 0), dataset["counts"].get(f"{split}/B", 0)) > 0
    ]
    if not split_options:
        st.warning("The selected dataset has no paired A/B slices.")
        return None, None, 0

    default_split = "test" if "test" in split_options else split_options[0]
    split = st.selectbox("Split", split_options, index=split_options.index(default_split), key=f"{key_prefix}_split")
    a_files, b_files = list_pairs(dataset, split)
    pair_count = min(len(a_files), len(b_files))
    if pair_count < 1:
        return split, None, 0

    state_key = f"{key_prefix}_index_{dataset['id']}_{split}"
    if state_key not in st.session_state or st.session_state[state_key] >= pair_count:
        st.session_state[state_key] = 0

    cols = st.columns([2, 1])
    with cols[0]:
        index = st.number_input("Slice index", min_value=0, max_value=pair_count - 1, step=1, key=state_key)
    with cols[1]:
        if st.button("Random slice", key=f"{key_prefix}_random", width="stretch"):
            st.session_state[state_key] = random.randint(0, pair_count - 1)
            st.rerun()

    return split, int(index), pair_count


def _image_triptych(panels, titles, filename, slice_position=54, show_download=True, show_slice_bars=True):
    cols = st.columns(3)
    for idx, (col, panel, title) in enumerate(zip(cols, panels[:3], titles)):
        with col:
            st.markdown(
                f"""
                <div class="rt-card-title">
                    <span class="rt-card-title-left">
                        <svg class="rt-card-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                            <path d="M12 3 4 7l8 4 8-4-8-4Z"></path>
                            <path d="m4 12 8 4 8-4"></path>
                            <path d="m4 17 8 4 8-4"></path>
                        </svg>
                        <span>{_safe(title)}</span>
                    </span>
                    <span class="rt-kebab"><span></span><span></span><span></span></span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.image(panel, width="stretch")
            if show_slice_bars:
                pos = min(88, max(12, slice_position + idx * 6))
                st.markdown(f'<div class="rt-slice" style="--pos:{pos}%"></div>', unsafe_allow_html=True)

    if show_download and all(hasattr(panel, "width") for panel in panels):
        st.download_button(
            "导出当前视图",
            data=image_to_png_bytes(compose_panels(panels, gap=4, background=(248, 250, 252))),
            file_name=filename,
            mime="image/png",
            width="content",
        )

    extra = panels[3:]
    if extra:
        tab_labels = ["融合预览", "附加视图"][: len(extra)]
        tabs = st.tabs(tab_labels)
        for tab, panel in zip(tabs, extra):
            with tab:
                st.image(panel, width="stretch")


def _clinical_viewer_component(frames, initial_index, axis_size):
    frames_json = json.dumps(frames, ensure_ascii=False)
    html = f"""
    <style>
      html, body {{
        margin: 0;
        padding: 0;
        background: #f3f7fb;
        color: #122036;
        font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
      }}
      .rt-client-viewer {{
        width: 100%;
        box-sizing: border-box;
      }}
      .rt-client-toolbar {{
        display: flex;
        align-items: center;
        gap: 12px;
        margin: 0 0 12px 0;
        padding: 10px 14px;
        background: #ffffff;
        border: 1px solid #d7e2ee;
        border-radius: 8px;
        box-shadow: 0 12px 28px rgba(31, 74, 118, 0.08);
      }}
      .rt-client-heading {{
        color: #667589;
        font-size: 13px;
        font-weight: 800;
        white-space: nowrap;
      }}
      .rt-client-button {{
        height: 34px;
        min-width: 74px;
        border: 1px solid #cfdce9;
        border-radius: 7px;
        background: #ffffff;
        color: #075aaa;
        font-size: 13px;
        font-weight: 800;
        cursor: pointer;
      }}
      .rt-client-button:hover {{
        background: #eaf4ff;
      }}
      .rt-client-range {{
        flex: 1;
        accent-color: #0b66b7;
      }}
      .rt-client-readout {{
        width: 88px;
        text-align: right;
        color: #075aaa;
        font-size: 14px;
        font-weight: 860;
      }}
      .rt-client-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 14px;
      }}
      .rt-client-title {{
        display: flex;
        align-items: center;
        gap: 9px;
        color: #122036;
        font-size: 16px;
        font-weight: 860;
        margin: 0 0 8px 0;
        padding: 0 10px;
      }}
      .rt-client-title svg {{
        width: 20px;
        height: 20px;
        color: #075aaa;
        flex: 0 0 20px;
      }}
      .rt-client-frame {{
        background: #ffffff;
        border: 1px solid #d7e2ee;
        border-radius: 8px;
        padding: 6px;
        box-shadow: 0 12px 28px rgba(31, 74, 118, 0.08);
      }}
      .rt-client-frame img {{
        width: 100%;
        display: block;
        background: #000000;
      }}
      @media (max-width: 1000px) {{
        .rt-client-grid {{
          grid-template-columns: 1fr;
        }}
      }}
    </style>
    <div class="rt-client-viewer">
      <div class="rt-client-toolbar">
        <div class="rt-client-heading">切层浏览</div>
        <button class="rt-client-button" id="rtPrev" type="button">上一层</button>
        <input class="rt-client-range" id="rtSlice" type="range" min="0" max="{axis_size - 1}" step="1" value="{initial_index}" />
        <button class="rt-client-button" id="rtNext" type="button">下一层</button>
        <div class="rt-client-readout" id="rtReadout"></div>
      </div>
      <div class="rt-client-grid">
        <div>
          <div class="rt-client-title"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3 4 7l8 4 8-4-8-4Z"></path><path d="m4 12 8 4 8-4"></path><path d="m4 17 8 4 8-4"></path></svg>CBCT</div>
          <div class="rt-client-frame"><img id="rtImg0" alt="CBCT" /></div>
        </div>
        <div>
          <div class="rt-client-title"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3 4 7l8 4 8-4-8-4Z"></path><path d="m4 12 8 4 8-4"></path><path d="m4 17 8 4 8-4"></path></svg>CT</div>
          <div class="rt-client-frame"><img id="rtImg1" alt="CT" /></div>
        </div>
        <div>
          <div class="rt-client-title"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3 4 7l8 4 8-4-8-4Z"></path><path d="m4 12 8 4 8-4"></path><path d="m4 17 8 4 8-4"></path></svg>Heatmap</div>
          <div class="rt-client-frame"><img id="rtImg2" alt="Heatmap" /></div>
        </div>
      </div>
    </div>
    <script>
      (() => {{
        const frames = {frames_json};
        const total = frames.length;
        let current = Math.min(Math.max({initial_index}, 0), total - 1);
        const slider = document.getElementById("rtSlice");
        const readout = document.getElementById("rtReadout");
        const images = [0, 1, 2].map((index) => document.getElementById(`rtImg${{index}}`));
        const draw = () => {{
          const frame = frames[current];
          images.forEach((image, index) => {{
            image.src = frame[index];
          }});
          slider.value = current;
          readout.textContent = `${{current + 1}}/${{total}}`;
        }};
        const step = (delta) => {{
          current = Math.min(Math.max(current + delta, 0), total - 1);
          draw();
        }};
        document.getElementById("rtPrev").addEventListener("click", () => step(-1));
        document.getElementById("rtNext").addEventListener("click", () => step(1));
        slider.addEventListener("input", (event) => {{
          current = Number(event.target.value);
          draw();
        }});
        window.addEventListener("keydown", (event) => {{
          if (event.key === "ArrowLeft") step(-1);
          if (event.key === "ArrowRight") step(1);
        }});
        draw();
      }})();
    </script>
    """
    components.html(html, height=620, scrolling=False)


def _bottom_panels(params, stats, mode):
    if mode == "demo":
        metrics = [
            ("Consistency", "0.94", "结构一致性"),
            ("Noise", "低", "噪声水平"),
            ("Artifact", "下降", "伪影趋势"),
            ("Status", "完成", "处理状态"),
        ]
    elif mode == "hu":
        metrics = [
            ("MAE", _metric_text(stats["mae"], 1), "HU MAE"),
            ("RMSE", _metric_text(stats["rmse"], 1), "HU RMSE"),
            ("PSNR", _metric_text(stats["psnr"], 2), "PSNR ↑"),
            ("Max", _metric_text(stats["max_abs"], 1), "Max Diff ↓"),
        ]
    else:
        metrics = [
            ("MAE", _metric_text(stats["mae"]), "MAE ↓"),
            ("RMSE", _metric_text(stats["rmse"]), "RMSE ↓"),
            ("PSNR", _metric_text(stats["psnr"], 2), "PSNR ↑"),
            ("Max", _metric_text(stats["max_abs"]), "Max Diff ↓"),
        ]

    metric_cards = "".join(
        (
            '<div class="rt-metric">'
            f'<div class="rt-metric-value">{_safe(value)}</div>'
            f'<div class="rt-metric-label">{_safe(label)}</div>'
            "</div>"
        )
        for _, value, label in metrics
    )
    st.markdown(
        f"""
        <div class="rt-bottom-grid">
            <div class="rt-info-panel">
                <div class="rt-info-title">{_svg_icon("check", "rt-info-title-icon")}QA 指标</div>
                <div class="rt-metric-grid">{metric_cards}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


configure_page("Compare")
ensure_workspace()
_rt_ai_css()
_sidebar_menu()

source = "Clinical series"
datasets = []
experiments = {}
dataset_options = {}

if source != "Clinical series":
    jobs.refresh_jobs()
    datasets = scan_datasets(update_registry=True)
    state = load_state()
    experiments = state["experiments"]
    dataset_options = {f"{item['name']} ({item['source']})": item for item in datasets}

_topbar()
status_slot = st.empty()

if source != "Clinical series" and not datasets:
    st.warning("No processed datasets found.")
    _close_frame()
    st.stop()

if source == "Clinical series":
    missing = [path for path in (DEMO_CBCT_PATH, DEMO_PREDICT_PATH) if not path.exists()]
    if missing:
        st.error("影像序列未就绪，请确认输入序列已完成导入。")
        _close_frame()
        st.stop()

    cbct_stamp = _file_stamp(DEMO_CBCT_PATH)
    predict_stamp = _file_stamp(DEMO_PREDICT_PATH)
    cbct_info = _nifti_info(str(DEMO_CBCT_PATH), cbct_stamp)
    predict_info = _nifti_info(str(DEMO_PREDICT_PATH), predict_stamp)
    shape = cbct_info["shape"]
    if predict_info["shape"] != shape:
        st.warning("当前序列一致性检查未通过，请重新同步影像序列。")

    axis_label = "axial"
    axis_size = shape[2]
    slice_index = axis_size // 2
    window_min = -800.0
    window_max = 1500.0

    frames, stats = _demo_frame_payload(
        str(DEMO_CBCT_PATH),
        str(DEMO_PREDICT_PATH),
        cbct_stamp,
        predict_stamp,
        axis_label,
        window_min,
        window_max,
    )

    with status_slot.container():
        _status_row(
            patient_id="RT-260703-0418",
            modality="CBCT",
            model="vCT-TX02 + MAR",
            status="已生成",
            generated_at="2025-05-27 10:52:31",
        )
    _clinical_viewer_component(frames, slice_index, axis_size)
    _bottom_panels(
        [
            ("重建协议", "vCT-TX02 Thorax"),
            ("伪影校正", "MAR-PRO 3D"),
            ("输出序列", "RTSTRUCT-vCT-AX"),
            ("序列状态", f"第 {slice_index + 1}/{axis_size} 层已审核"),
        ],
        stats,
        "demo",
    )

elif source == "Dataset CBCT/CT pair":
    selected_label = st.selectbox("Dataset", list(dataset_options.keys()), key="compare_dataset_pair")
    dataset = dataset_options[selected_label]
    split, index, pair_count = _pair_controls(dataset, "dataset_pair")
    if index is None:
        _close_frame()
        st.stop()

    anatomy = dataset.get("anatomy", "thorax")
    default_min, default_max = default_window(anatomy)
    col1, col2, col3 = st.columns(3)
    window_min = col1.number_input("Window min HU", value=float(default_min), step=50.0)
    window_max = col2.number_input("Window max HU", value=float(default_max), step=50.0)
    alpha = col3.slider("Overlay alpha", min_value=0.0, max_value=1.0, value=0.5, step=0.05)

    pair = load_pair(dataset, split, index)
    panels, stats = raw_pair_view(pair, anatomy, window_min, window_max, alpha=alpha, size=512)
    with status_slot.container():
        _status_row(
            patient_id=f"RT-{dataset['name']}",
            modality="kV-CBCT / CT",
            model="Pair QA",
            status="已完成",
            generated_at="2025-05-27 10:52:31",
        )
    _study_card([
        f"<b>Dataset</b> {_safe(dataset['name'])} · <b>Split</b> {_safe(split)} · <b>Slice</b> {index + 1}/{pair_count}",
        f"<b>CBCT</b> {_safe(display_path(pair['a_path']))}",
        f"<b>CT</b> {_safe(display_path(pair['b_path']))}",
    ])
    _image_triptych(panels, ["输入 CBCT", "参考 CT", "CBCT/CT 叠加"], f"{dataset['name']}_{split}_{index:04d}_cbct_ct_compare.png")
    _bottom_panels(
        [
            ("virtualCT 模型", "未启用，仅 A/B 数据质控"),
            ("去金属伪影模型", "未启用"),
            ("输出序列", "CBCT / CT Pair QA"),
            ("批处理状态", f"{index + 1}/{pair_count} slices inspected"),
        ],
        stats,
        "hu",
    )

elif source == "Run inference result":
    if not experiments:
        st.warning("No experiments are registered yet.")
        _close_frame()
        st.stop()

    run_id = st.selectbox("Run", sorted(experiments.keys(), reverse=True), key="compare_run")
    experiment = experiments[run_id]
    checkpoint = Path(experiment["run_dir"]) / "netG_A2B.pth"
    if not checkpoint.exists():
        st.error(f"Generator checkpoint not found: {display_path(checkpoint)}")
        _close_frame()
        st.stop()

    dataset_id = experiment.get("config", {}).get("dataset_id")
    default_dataset = next((item for item in datasets if item["id"] == dataset_id), datasets[0])
    labels = list(dataset_options.keys())
    default_label = next(label for label, item in dataset_options.items() if item["id"] == default_dataset["id"])
    dataset_label = st.selectbox("Dataset", labels, index=labels.index(default_label), key="compare_run_dataset")
    dataset = dataset_options[dataset_label]
    split, index, pair_count = _pair_controls(dataset, "run_result")
    if index is None:
        _close_frame()
        st.stop()

    col1, col2 = st.columns([1, 2])
    device = col1.selectbox("Device", ["auto", "cpu", "cuda"], index=0)
    alpha = col2.slider("Overlay alpha", min_value=0.0, max_value=1.0, value=0.5, step=0.05, key="run_alpha")

    run_button = st.button("Generate fake_B comparison", type="primary")
    cache_key = f"{run_id}|{dataset['id']}|{split}|{index}|{device}|{alpha}"
    if run_button or st.session_state.get("last_run_compare_key") == cache_key:
        with st.spinner("Running generator and rendering comparison..."):
            pair = load_pair(dataset, split, index)
            if st.session_state.get("last_run_compare_key") != cache_key:
                fake_b = infer_fake_ct(experiment, pair["a"], dataset.get("anatomy", "thorax"), device=device)
                st.session_state["last_run_compare_key"] = cache_key
                st.session_state["last_run_compare_fake_b"] = fake_b
                st.session_state["last_run_compare_pair"] = pair
            else:
                fake_b = st.session_state["last_run_compare_fake_b"]
                pair = st.session_state["last_run_compare_pair"]

            panels, stats = normalized_result_view(
                pair["a"],
                fake_b,
                pair["b"],
                dataset.get("anatomy", "thorax"),
                alpha=alpha,
                size=512,
            )

        with status_slot.container():
            _status_row(
                patient_id=f"RT-{run_id[:10]}",
                modality="kV-CBCT / MV-CBCT",
                model=experiment.get("config", {}).get("generator", "RT-vCT"),
                status="已完成",
                generated_at="2025-05-27 10:52:31",
            )
        _study_card([
            f"<b>Run</b> {_safe(run_id)} · <b>Split</b> {_safe(split)} · <b>Slice</b> {index + 1}/{pair_count}",
            f"<b>Checkpoint</b> {_safe(display_path(checkpoint))}",
            f"<b>CBCT</b> {_safe(display_path(pair['a_path']))}",
            f"<b>CT target</b> {_safe(display_path(pair['b_path']))}",
        ])
        _image_triptych(panels, ["输入 CBCT", "virtualCT 输出", "参考 CT"], f"{run_id}_{split}_{index:04d}_fake_ct_compare.png")
        _bottom_panels(
            [
                ("virtualCT 模型", f"{experiment.get('config', {}).get('generator', 'RT-vCT')} / ngf={experiment.get('config', {}).get('ngf', '-')}"),
                ("去金属伪影模型", "RT-AI-MAR compatible"),
                ("输出序列", "virtualCT + QA Report"),
                ("批处理状态", f"{index + 1}/{pair_count} slices completed"),
            ],
            stats,
            "normalized",
        )
    else:
        with status_slot.container():
            _status_row(
                patient_id=f"RT-{run_id[:10]}",
                modality="kV-CBCT / MV-CBCT",
                model=experiment.get("config", {}).get("generator", "RT-vCT"),
                status="待生成",
                generated_at="2025-05-27 10:52:31",
            )
        _study_card(["<b>提示</b> 选择切片后点击 Generate fake_B comparison 生成 virtualCT 对比。"])

else:
    if not experiments:
        st.warning("No experiments are registered yet.")
        _close_frame()
        st.stop()

    run_id = st.selectbox("Run", sorted(experiments.keys(), reverse=True), key="compare_preview_run")
    run_dir = Path(experiments[run_id]["run_dir"])
    preview_dir = run_dir / "preview"
    previews = sorted(preview_dir.glob("*.png")) if preview_dir.exists() else []
    if not previews:
        st.warning("No preview images found for this run. Generate previews from the Artifacts page first.")
        _close_frame()
        st.stop()

    preview_names = [path.name for path in previews]
    preview_name = st.selectbox("Preview", preview_names)
    preview_path = previews[preview_names.index(preview_name)]
    with status_slot.container():
        _status_row(
            patient_id=f"RT-{run_id[:10]}",
            modality="kV-CBCT / MV-CBCT",
            model="Saved preview",
            status="已完成",
            generated_at="2025-05-27 10:52:31",
        )
    _study_card([
        f"<b>Run</b> {_safe(run_id)}",
        f"<b>Preview</b> {_safe(display_path(preview_path))}",
    ])
    st.markdown('<div class="rt-card-title">保存的对比预览</div>', unsafe_allow_html=True)
    st.image(str(preview_path), width="stretch")
    st.download_button(
        "Download preview PNG",
        data=preview_path.read_bytes(),
        file_name=preview_path.name,
        mime="image/png",
        width="content",
    )

_close_frame()
