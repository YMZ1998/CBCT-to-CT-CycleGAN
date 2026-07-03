import base64
import json
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from training_platform.core.compare import clinical_viewer_panel, difference_heatmap, unit_to_rgb, window_to_unit
from training_platform.core.paths import PROJECT_ROOT, ensure_workspace
from training_platform.core.ui import callout, configure_page, detail_grid, metric_cards, render_shell, section_header


DEMO_CBCT_PATH = PROJECT_ROOT / "installer" / "result" / "origin_cbct.nii.gz"
DEMO_CT_PATH = PROJECT_ROOT / "installer" / "result" / "predict.nii.gz"
VIEWER_RENDER_VERSION = 6
PANEL_WIDTH = 640
PANEL_HEIGHT = 520

WINDOW_PRESETS = {
    "Lung": {"label": "肺窗", "wl": -600.0, "ww": 1500.0},
    "Soft": {"label": "软组织", "wl": 40.0, "ww": 400.0},
    "Bone": {"label": "骨窗", "wl": 400.0, "ww": 1800.0},
    "Wide": {"label": "宽窗", "wl": 250.0, "ww": 2400.0},
    "Custom": {"label": "自定义", "wl": -600.0, "ww": 1500.0},
}


def _file_stamp(path):
    return int(Path(path).stat().st_mtime_ns)


def _file_modified_text(path):
    return datetime.fromtimestamp(Path(path).stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


@st.cache_resource(show_spinner=False)
def _nifti_volume(path, stamp):
    import nibabel as nib

    image = nib.load(str(path))
    return {
        "volume": np.asarray(image.dataobj, dtype=np.float32),
        "shape": tuple(int(v) for v in image.shape[:3]),
    }


def _nifti_slice(path, stamp, index):
    volume_info = _nifti_volume(path, stamp)
    data = volume_info["volume"]
    shape = volume_info["shape"]
    index = max(0, min(int(index), shape[2] - 1))
    return np.squeeze(data[:, :, index].T).copy()


def _jpeg_data_uri(image, quality=76):
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=False, progressive=False)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _window_bounds(window_level, window_width):
    window_width = max(float(window_width), 1.0)
    window_level = float(window_level)
    half = window_width / 2.0
    return window_level - half, window_level + half


def _window_volume_to_unit(volume, window_min, window_max):
    clipped = np.clip(volume.astype(np.float32), float(window_min), float(window_max))
    return np.clip((clipped - float(window_min)) / (float(window_max) - float(window_min)), 0.0, 1.0)


def _global_ssim(reference, moving, mask=None, data_range=1.0):
    reference = reference.astype(np.float64)
    moving = moving.astype(np.float64)
    if mask is not None:
        reference = reference[mask]
        moving = moving[mask]
    if reference.size == 0 or moving.size == 0:
        return 0.0

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ref_mean = float(reference.mean())
    mov_mean = float(moving.mean())
    ref_var = float(((reference - ref_mean) ** 2).mean())
    mov_var = float(((moving - mov_mean) ** 2).mean())
    covariance = float(((reference - ref_mean) * (moving - mov_mean)).mean())
    denominator = (ref_mean**2 + mov_mean**2 + c1) * (ref_var + mov_var + c2)
    if denominator <= 1e-12:
        return 1.0 if np.allclose(reference, moving) else 0.0
    return float(((2 * ref_mean * mov_mean + c1) * (2 * covariance + c2)) / denominator)


def _metric_mask(cbct_unit, ct_unit, min_pixels=64):
    mask = np.maximum(cbct_unit, ct_unit) > 0.035
    if int(mask.sum()) < int(min_pixels):
        mask = np.ones(cbct_unit.shape, dtype=bool)
    return mask


def _format_metric(value, digits=1):
    if np.isinf(value):
        return "inf"
    return f"{float(value):.{digits}f}"


def _slice_metrics(cbct_hu, ct_hu, cbct_unit, ct_unit):
    mask = _metric_mask(cbct_unit, ct_unit)
    hu_delta = (ct_hu.astype(np.float32) - cbct_hu.astype(np.float32))[mask]
    unit_delta = (ct_unit.astype(np.float32) - cbct_unit.astype(np.float32))[mask]
    rmse_unit = float(np.sqrt(np.mean(unit_delta * unit_delta)))
    return {
        "ssim": _global_ssim(cbct_unit, ct_unit, mask=mask, data_range=1.0),
        "mae_hu": float(np.mean(np.abs(hu_delta))),
        "rmse_hu": float(np.sqrt(np.mean(hu_delta * hu_delta))),
        "psnr_db": float("inf") if rmse_unit <= 1e-12 else float(20.0 * np.log10(1.0 / rmse_unit)),
    }


def _render_slice(cbct_slice, ct_slice, window_min, window_max, metadata):
    cbct_unit = window_to_unit(cbct_slice, window_min, window_max)
    ct_unit = window_to_unit(ct_slice, window_min, window_max)
    heatmap, _ = difference_heatmap(cbct_unit, ct_unit)
    stats = _slice_metrics(cbct_slice, ct_slice, cbct_unit, ct_unit)
    panels = [
        clinical_viewer_panel(
            unit_to_rgb(cbct_unit),
            "CBCT",
            "",
            width=PANEL_WIDTH,
            height=PANEL_HEIGHT,
            metadata=metadata,
            show_tools=False,
        ),
        clinical_viewer_panel(
            unit_to_rgb(ct_unit),
            "CT",
            "",
            width=PANEL_WIDTH,
            height=PANEL_HEIGHT,
            metadata=metadata,
            show_tools=False,
        ),
        clinical_viewer_panel(
            heatmap,
            "Heatmap",
            "",
            heatmap=True,
            width=PANEL_WIDTH,
            height=PANEL_HEIGHT,
            metadata=metadata,
            show_tools=False,
        ),
    ]
    return [_jpeg_data_uri(panel) for panel in panels], stats


@st.cache_data(show_spinner=False, max_entries=8)
def _volume_metrics(cbct_path, ct_path, cbct_stamp, ct_stamp, window_min, window_max):
    cbct = _nifti_volume(cbct_path, cbct_stamp)["volume"]
    ct = _nifti_volume(ct_path, ct_stamp)["volume"]
    if cbct.shape != ct.shape:
        common_shape = tuple(min(a, b) for a, b in zip(cbct.shape, ct.shape))
        slices = tuple(slice(0, size) for size in common_shape)
        cbct = cbct[slices]
        ct = ct[slices]

    cbct_unit = _window_volume_to_unit(cbct, window_min, window_max)
    ct_unit = _window_volume_to_unit(ct, window_min, window_max)
    body_mask = _metric_mask(cbct_unit, ct_unit, min_pixels=256)
    hu_delta = (ct.astype(np.float32) - cbct.astype(np.float32))[body_mask]
    unit_delta = ct_unit[body_mask] - cbct_unit[body_mask]
    rmse_unit = float(np.sqrt(np.mean(unit_delta * unit_delta)))
    return {
        "ssim": _global_ssim(cbct_unit, ct_unit, mask=body_mask, data_range=1.0),
        "mae_hu": float(np.mean(np.abs(hu_delta))),
        "rmse_hu": float(np.sqrt(np.mean(hu_delta * hu_delta))),
        "psnr_db": float("inf") if rmse_unit <= 1e-12 else float(20.0 * np.log10(1.0 / rmse_unit)),
    }


@st.cache_data(show_spinner=False, max_entries=8)
def _viewer_payload(cbct_path, ct_path, cbct_stamp, ct_stamp, window_min, window_max, render_version):
    shape = _nifti_volume(cbct_path, cbct_stamp)["shape"]
    total = shape[2]
    middle = total // 2
    frames = []
    slice_stats = []
    metadata = f"{shape[0]} x {shape[1]}   |   WW: {window_max - window_min:.0f}   WL: {(window_max + window_min) / 2:.0f}"
    for index in range(total):
        cbct_slice = _nifti_slice(cbct_path, cbct_stamp, index)
        ct_slice = _nifti_slice(ct_path, ct_stamp, index)
        frame, stats = _render_slice(cbct_slice, ct_slice, window_min, window_max, metadata)
        frames.append(frame)
        slice_stats.append(stats)
    return frames, slice_stats, middle


def _viewer_component(frames, slice_stats, initial_index):
    frames_json = json.dumps(frames, ensure_ascii=False)
    stats_json = json.dumps(slice_stats, ensure_ascii=False)
    html = f"""
    <style>
      html, body {{
        margin: 0;
        padding: 0;
        background: #eef4fa;
        color: #122036;
        font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
      }}
      * {{
        box-sizing: border-box;
      }}
      .viewer {{
        width: 100%;
      }}
      .toolbar,
      .metrics {{
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 12px;
        padding: 10px 12px;
        background: #ffffff;
        border: 1px solid #d7e2ee;
        border-radius: 8px;
        box-shadow: 0 12px 28px rgba(31, 74, 118, 0.08);
      }}
      .toolbar-title {{
        color: #667589;
        font-size: 13px;
        font-weight: 800;
        white-space: nowrap;
      }}
      .tool-button {{
        height: 34px;
        min-width: 52px;
        border: 1px solid #cfdce9;
        border-radius: 7px;
        background: #ffffff;
        color: #075aaa;
        font-size: 13px;
        font-weight: 820;
        cursor: pointer;
        user-select: none;
      }}
      .tool-button:hover {{
        background: #eaf4ff;
      }}
      .tool-button.active {{
        background: #075aaa;
        border-color: #075aaa;
        color: #ffffff;
      }}
      input[type="range"] {{
        flex: 1;
        min-width: 160px;
        accent-color: #075aaa;
      }}
      .readout {{
        min-width: 78px;
        text-align: right;
        color: #075aaa;
        font-size: 14px;
        font-weight: 860;
      }}
      .metrics {{
        justify-content: flex-start;
        gap: 14px;
        overflow: hidden;
      }}
      .metric {{
        min-width: 126px;
        padding: 8px 12px;
        border: 1px solid #e2ecf6;
        border-radius: 7px;
        background: #fbfdff;
      }}
      .metric-label {{
        color: #667589;
        font-size: 12px;
        font-weight: 800;
      }}
      .metric-value {{
        color: #075aaa;
        font-size: 18px;
        line-height: 1.2;
        font-weight: 880;
        margin-top: 3px;
      }}
      .grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 14px;
      }}
      .panel-title {{
        display: flex;
        align-items: center;
        gap: 9px;
        color: #122036;
        font-size: 16px;
        font-weight: 860;
        margin: 0 0 8px 0;
        padding: 0 10px;
      }}
      .panel-title svg {{
        width: 20px;
        height: 20px;
        color: #075aaa;
      }}
      .frame {{
        position: relative;
        height: min(60vh, 650px);
        min-height: 500px;
        background: #ffffff;
        border: 1px solid #d7e2ee;
        border-radius: 8px;
        padding: 6px;
        box-shadow: 0 12px 28px rgba(31, 74, 118, 0.08);
        overflow: hidden;
      }}
      .stage {{
        width: 100%;
        height: 100%;
        overflow: hidden;
        background: #000000;
        cursor: grab;
        touch-action: none;
      }}
      .stage.dragging {{
        cursor: grabbing;
      }}
      .stage img {{
        width: 100%;
        height: 100%;
        display: block;
        object-fit: contain;
        transform-origin: center center;
        will-change: transform;
        user-select: none;
        pointer-events: none;
      }}
      @media (max-width: 1200px) {{
        .grid {{
          grid-template-columns: 1fr;
        }}
        .frame {{
          height: 620px;
        }}
      }}
    </style>
    <div class="viewer" tabindex="0" id="viewer">
      <div class="toolbar">
        <div class="toolbar-title">切层</div>
        <button class="tool-button" id="prev" type="button">上一层</button>
        <input id="slice" type="range" min="0" max="0" step="1" value="{initial_index}" />
        <button class="tool-button" id="next" type="button">下一层</button>
        <div class="readout" id="readout"></div>
        <button class="tool-button" id="zoomOut" type="button" title="缩小">-</button>
        <button class="tool-button" id="zoomIn" type="button" title="放大">+</button>
        <button class="tool-button" id="fit" type="button" title="适配窗口">适配</button>
        <button class="tool-button" id="reset" type="button" title="重置视图">重置</button>
        <button class="tool-button" id="export" type="button" title="导出当前层">导出</button>
      </div>
      <div class="metrics">
        <div class="metric"><div class="metric-label">当前层 SSIM</div><div class="metric-value" id="mSsim"></div></div>
        <div class="metric"><div class="metric-label">MAE HU</div><div class="metric-value" id="mMae"></div></div>
        <div class="metric"><div class="metric-label">RMSE HU</div><div class="metric-value" id="mRmse"></div></div>
        <div class="metric"><div class="metric-label">PSNR dB</div><div class="metric-value" id="mPsnr"></div></div>
      </div>
      <div class="grid">
        <div>
          <div class="panel-title">{_viewer_icon()}CBCT</div>
          <div class="frame"><div class="stage"><img id="img0" alt="CBCT" /></div></div>
        </div>
        <div>
          <div class="panel-title">{_viewer_icon()}CT</div>
          <div class="frame"><div class="stage"><img id="img1" alt="CT" /></div></div>
        </div>
        <div>
          <div class="panel-title">{_viewer_icon()}Heatmap</div>
          <div class="frame"><div class="stage"><img id="img2" alt="Heatmap" /></div></div>
        </div>
      </div>
    </div>
    <script>
      (() => {{
        const frames = {frames_json};
        const stats = {stats_json};
        const total = frames.length;
        let current = Math.min(Math.max({initial_index}, 0), total - 1);
        let scale = 1;
        let offsetX = 0;
        let offsetY = 0;
        let dragging = false;
        let dragStart = null;

        const root = document.getElementById("viewer");
        const slider = document.getElementById("slice");
        const readout = document.getElementById("readout");
        const stages = Array.from(document.querySelectorAll(".stage"));
        const images = [0, 1, 2].map((index) => document.getElementById(`img${{index}}`));
        slider.max = Math.max(total - 1, 0);

        const fmt = (value, digits) => Number.isFinite(value) ? Number(value).toFixed(digits) : "inf";
        const clamp = (value, low, high) => Math.min(Math.max(value, low), high);
        const applyTransform = () => {{
          const transform = `translate(${{offsetX}}px, ${{offsetY}}px) scale(${{scale}})`;
          images.forEach((image) => {{
            image.style.transform = transform;
          }});
        }};
        const setMetrics = () => {{
          const row = stats[current] || {{}};
          document.getElementById("mSsim").textContent = fmt(row.ssim, 3);
          document.getElementById("mMae").textContent = fmt(row.mae_hu, 1);
          document.getElementById("mRmse").textContent = fmt(row.rmse_hu, 1);
          document.getElementById("mPsnr").textContent = fmt(row.psnr_db, 1);
        }};
        const draw = () => {{
          const frame = frames[current];
          images.forEach((image, index) => {{
            image.src = frame[index];
          }});
          slider.value = current;
          readout.textContent = `${{current + 1}}/${{total}}`;
          setMetrics();
          applyTransform();
        }};
        const step = (delta) => {{
          const next = clamp(current + delta, 0, total - 1);
          if (next !== current) {{
            current = next;
            draw();
          }}
        }};
        const zoom = (factor) => {{
          scale = clamp(scale * factor, 0.65, 6);
          if (scale <= 1.01) {{
            scale = 1;
            offsetX = 0;
            offsetY = 0;
          }}
          applyTransform();
        }};
        const reset = () => {{
          scale = 1;
          offsetX = 0;
          offsetY = 0;
          applyTransform();
        }};
        const exportCurrent = async () => {{
          const loaded = await Promise.all(images.map((image) => new Promise((resolve) => {{
            if (image.complete) resolve(image);
            else image.onload = () => resolve(image);
          }})));
          const width = 1440;
          const panelWidth = width / 3;
          const height = 520;
          const canvas = document.createElement("canvas");
          canvas.width = width;
          canvas.height = height;
          const ctx = canvas.getContext("2d");
          ctx.fillStyle = "#eef4fa";
          ctx.fillRect(0, 0, width, height);
          ["CBCT", "CT", "Heatmap"].forEach((title, index) => {{
            const x = index * panelWidth + 12;
            ctx.fillStyle = "#122036";
            ctx.font = "bold 20px Segoe UI, Arial";
            ctx.fillText(title, x, 28);
            ctx.drawImage(loaded[index], x, 44, panelWidth - 24, height - 56);
          }});
          const link = document.createElement("a");
          link.download = `compare-slice-${{current + 1}}.png`;
          link.href = canvas.toDataURL("image/png");
          link.click();
        }};

        document.getElementById("prev").addEventListener("click", () => step(-1));
        document.getElementById("next").addEventListener("click", () => step(1));
        document.getElementById("zoomIn").addEventListener("click", () => zoom(1.2));
        document.getElementById("zoomOut").addEventListener("click", () => zoom(1 / 1.2));
        document.getElementById("fit").addEventListener("click", reset);
        document.getElementById("reset").addEventListener("click", reset);
        document.getElementById("export").addEventListener("click", exportCurrent);
        slider.addEventListener("input", (event) => {{
          current = Number(event.target.value);
          draw();
        }});
        root.addEventListener("keydown", (event) => {{
          if (event.key === "ArrowLeft") {{
            event.preventDefault();
            step(-1);
          }}
          if (event.key === "ArrowRight") {{
            event.preventDefault();
            step(1);
          }}
          if (event.key === "+" || event.key === "=") {{
            event.preventDefault();
            zoom(1.2);
          }}
          if (event.key === "-") {{
            event.preventDefault();
            zoom(1 / 1.2);
          }}
          if (event.key === "0") {{
            event.preventDefault();
            reset();
          }}
        }});
        stages.forEach((stage) => {{
          stage.addEventListener("wheel", (event) => {{
            event.preventDefault();
            if (event.ctrlKey) {{
              zoom(event.deltaY < 0 ? 1.12 : 1 / 1.12);
            }} else {{
              step(event.deltaY > 0 ? 1 : -1);
            }}
          }}, {{ passive: false }});
          stage.addEventListener("pointerdown", (event) => {{
            dragging = true;
            dragStart = {{ x: event.clientX, y: event.clientY, offsetX, offsetY }};
            stage.setPointerCapture(event.pointerId);
            stages.forEach((item) => item.classList.add("dragging"));
            root.focus();
          }});
          stage.addEventListener("pointermove", (event) => {{
            if (!dragging || !dragStart) return;
            offsetX = dragStart.offsetX + event.clientX - dragStart.x;
            offsetY = dragStart.offsetY + event.clientY - dragStart.y;
            applyTransform();
          }});
          stage.addEventListener("pointerup", () => {{
            dragging = false;
            dragStart = null;
            stages.forEach((item) => item.classList.remove("dragging"));
          }});
          stage.addEventListener("dblclick", reset);
        }});
        draw();
        root.focus();
      }})();
    </script>
    """
    components.html(html, height=835, scrolling=False)


def _viewer_icon():
    return (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">'
        '<path d="M12 3 4 7l8 4 8-4-8-4Z"></path>'
        '<path d="m4 12 8 4 8-4"></path>'
        '<path d="m4 17 8 4 8-4"></path>'
        "</svg>"
    )


configure_page("Compare")
render_shell("Compare", section="CBCT→CT")
ensure_workspace()

missing = [path for path in (DEMO_CBCT_PATH, DEMO_CT_PATH) if not path.exists()]
if missing:
    callout("影像序列未就绪。")
    st.stop()

cbct_stamp = _file_stamp(DEMO_CBCT_PATH)
ct_stamp = _file_stamp(DEMO_CT_PATH)
cbct_info = _nifti_volume(str(DEMO_CBCT_PATH), cbct_stamp)
ct_info = _nifti_volume(str(DEMO_CT_PATH), ct_stamp)

if cbct_info["shape"] != ct_info["shape"]:
    st.warning("当前序列尺寸不一致。")

preset_cols = st.columns([1.0, 0.8, 0.8, 4.0])
with preset_cols[0]:
    preset_key = st.selectbox(
        "窗",
        list(WINDOW_PRESETS.keys()),
        format_func=lambda key: WINDOW_PRESETS[key]["label"],
        label_visibility="collapsed",
    )
with preset_cols[1]:
    window_level = st.number_input(
        "WL",
        value=float(WINDOW_PRESETS[preset_key]["wl"]),
        step=10.0,
        format="%.0f",
        label_visibility="collapsed",
    )
with preset_cols[2]:
    window_width = st.number_input(
        "WW",
        value=float(WINDOW_PRESETS[preset_key]["ww"]),
        min_value=1.0,
        step=10.0,
        format="%.0f",
        label_visibility="collapsed",
    )

window_min, window_max = _window_bounds(window_level, window_width)

frames, slice_stats, initial_index = _viewer_payload(
    str(DEMO_CBCT_PATH),
    str(DEMO_CT_PATH),
    cbct_stamp,
    ct_stamp,
    float(window_min),
    float(window_max),
    VIEWER_RENDER_VERSION,
)
volume_stats = _volume_metrics(str(DEMO_CBCT_PATH), str(DEMO_CT_PATH), cbct_stamp, ct_stamp, float(window_min), float(window_max))

detail_grid(
    [
        ("CBCT", DEMO_CBCT_PATH.name),
        ("CT", DEMO_CT_PATH.name),
        ("尺寸", " x ".join(map(str, cbct_info["shape"]))),
        ("切片", len(frames)),
        ("更新", _file_modified_text(DEMO_CT_PATH)),
    ]
)

section_header("影像对比")
_viewer_component(frames, slice_stats, initial_index)

section_header("全体积指标")
metric_cards(
    [
        {"label": "SSIM", "value": f"{volume_stats['ssim']:.3f}", "accent": "#075aaa"},
        {"label": "MAE HU", "value": _format_metric(volume_stats["mae_hu"], 1), "accent": "#0f9f95"},
        {"label": "RMSE HU", "value": _format_metric(volume_stats["rmse_hu"], 1), "accent": "#7c3aed"},
        {"label": "PSNR dB", "value": _format_metric(volume_stats["psnr_db"], 1), "accent": "#17864b"},
    ]
)
