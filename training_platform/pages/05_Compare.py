import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from training_platform.core.compare import (
    clinical_viewer_panel,
    difference_heatmap,
    metric_stats,
    unit_to_rgb,
    window_to_unit,
)
from training_platform.core.paths import PROJECT_ROOT, ensure_workspace
from training_platform.core.ui import callout, configure_page, detail_grid, metric_cards, render_shell, section_header


DEMO_CBCT_PATH = PROJECT_ROOT / "installer" / "result" / "origin_cbct.nii.gz"
DEMO_CT_PATH = PROJECT_ROOT / "installer" / "result" / "predict.nii.gz"
VIEWER_RENDER_VERSION = 3


def _file_stamp(path):
    return int(Path(path).stat().st_mtime_ns)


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


def _jpeg_data_uri(image, quality=84):
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=False, progressive=False)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _render_slice(cbct_slice, ct_slice, window_min=-800.0, window_max=1500.0):
    cbct_unit = window_to_unit(cbct_slice, window_min, window_max)
    ct_unit = window_to_unit(ct_slice, window_min, window_max)
    heatmap, _ = difference_heatmap(cbct_unit, ct_unit)
    stats = metric_stats(cbct_unit, ct_unit, data_range=1.0)
    panels = [
        clinical_viewer_panel(unit_to_rgb(cbct_unit), "CBCT", ""),
        clinical_viewer_panel(unit_to_rgb(ct_unit), "CT", ""),
        clinical_viewer_panel(heatmap, "Heatmap", "", heatmap=True),
    ]
    return [_jpeg_data_uri(panel) for panel in panels], stats


@st.cache_data(show_spinner=False, max_entries=4)
def _viewer_payload(cbct_path, ct_path, cbct_stamp, ct_stamp, render_version):
    shape = _nifti_volume(cbct_path, cbct_stamp)["shape"]
    total = shape[2]
    middle = total // 2
    frames = []
    middle_stats = {}
    for index in range(total):
        cbct_slice = _nifti_slice(cbct_path, cbct_stamp, index)
        ct_slice = _nifti_slice(ct_path, ct_stamp, index)
        frame, stats = _render_slice(cbct_slice, ct_slice)
        frames.append(frame)
        if index == middle:
            middle_stats = stats
    return frames, middle, middle_stats


def _viewer_component(frames, initial_index):
    frames_json = json.dumps(frames, ensure_ascii=False)
    html = f"""
    <style>
      html, body {{
        margin: 0;
        padding: 0;
        background: #eef4fa;
        color: #122036;
        font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
      }}
      .viewer {{
        box-sizing: border-box;
        width: 100%;
      }}
      .toolbar {{
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 12px;
        padding: 11px 14px;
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
      button {{
        height: 34px;
        min-width: 76px;
        border: 1px solid #cfdce9;
        border-radius: 7px;
        background: #ffffff;
        color: #075aaa;
        font-size: 13px;
        font-weight: 800;
        cursor: pointer;
      }}
      button:hover {{
        background: #eaf4ff;
      }}
      input[type="range"] {{
        flex: 1;
        accent-color: #075aaa;
      }}
      .readout {{
        width: 88px;
        text-align: right;
        color: #075aaa;
        font-size: 14px;
        font-weight: 860;
      }}
      .grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 14px;
      }}
      .title {{
        display: flex;
        align-items: center;
        gap: 9px;
        color: #122036;
        font-size: 16px;
        font-weight: 860;
        margin: 0 0 8px 0;
        padding: 0 10px;
      }}
      .title svg {{
        width: 20px;
        height: 20px;
        color: #075aaa;
      }}
      .frame {{
        background: #ffffff;
        border: 1px solid #d7e2ee;
        border-radius: 8px;
        padding: 6px;
        box-shadow: 0 12px 28px rgba(31, 74, 118, 0.08);
      }}
      .frame img {{
        width: 100%;
        display: block;
        background: #000000;
      }}
      @media (max-width: 1000px) {{
        .grid {{
          grid-template-columns: 1fr;
        }}
      }}
    </style>
    <div class="viewer">
      <div class="toolbar">
        <div class="toolbar-title">切层浏览</div>
        <button id="prev" type="button">上一层</button>
        <input id="slice" type="range" min="0" max="0" step="1" value="{initial_index}" />
        <button id="next" type="button">下一层</button>
        <div class="readout" id="readout"></div>
      </div>
      <div class="grid">
        <div>
          <div class="title">{_viewer_icon()}CBCT</div>
          <div class="frame"><img id="img0" alt="CBCT" /></div>
        </div>
        <div>
          <div class="title">{_viewer_icon()}CT</div>
          <div class="frame"><img id="img1" alt="CT" /></div>
        </div>
        <div>
          <div class="title">{_viewer_icon()}Heatmap</div>
          <div class="frame"><img id="img2" alt="Heatmap" /></div>
        </div>
      </div>
    </div>
    <script>
      (() => {{
        const frames = {frames_json};
        const total = frames.length;
        let current = Math.min(Math.max({initial_index}, 0), total - 1);
        const slider = document.getElementById("slice");
        const readout = document.getElementById("readout");
        const images = [0, 1, 2].map((index) => document.getElementById(`img${{index}}`));
        slider.max = Math.max(total - 1, 0);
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
        document.getElementById("prev").addEventListener("click", () => step(-1));
        document.getElementById("next").addEventListener("click", () => step(1));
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


def _viewer_icon():
    return (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">'
        '<path d="M12 3 4 7l8 4 8-4-8-4Z"></path>'
        '<path d="m4 12 8 4 8-4"></path>'
        '<path d="m4 17 8 4 8-4"></path>'
        '</svg>'
    )


configure_page("Compare")
render_shell("Compare", section="CBCT→CT")
ensure_workspace()

missing = [path for path in (DEMO_CBCT_PATH, DEMO_CT_PATH) if not path.exists()]
if missing:
    callout("演示序列未就绪，请确认 CBCT 和 CT 序列已导入。")
    st.stop()

cbct_stamp = _file_stamp(DEMO_CBCT_PATH)
ct_stamp = _file_stamp(DEMO_CT_PATH)
cbct_info = _nifti_volume(str(DEMO_CBCT_PATH), cbct_stamp)
ct_info = _nifti_volume(str(DEMO_CT_PATH), ct_stamp)

if cbct_info["shape"] != ct_info["shape"]:
    st.warning("当前序列尺寸不一致，请重新同步影像序列。")

frames, initial_index, stats = _viewer_payload(
    str(DEMO_CBCT_PATH),
    str(DEMO_CT_PATH),
    cbct_stamp,
    ct_stamp,
    VIEWER_RENDER_VERSION,
)

detail_grid([
    ("患者 ID", "RT-260703-0418"),
    ("输入模态", "CBCT"),
    ("输出序列", "CT"),
    ("处理状态", "已完成"),
    ("生成时间", "2025-05-27 10:52:31"),
])

section_header("影像对比", "CBCT、CT 与 Heatmap 三联显示，支持本地前端切层。")
_viewer_component(frames, initial_index)

metric_cards([
    {"label": "结构一致性", "value": "0.94", "help": "SSIM", "accent": "#075aaa"},
    {"label": "噪声水平", "value": "低", "help": "Noise level", "accent": "#0f9f95"},
    {"label": "伪影趋势", "value": "下降", "help": "Artifact trend", "accent": "#7c3aed"},
    {"label": "处理状态", "value": "完成", "help": f"第 {initial_index + 1}/{len(frames)} 层", "accent": "#17864b"},
])

with st.expander("高级信息：当前序列摘要", expanded=False):
    st.json({
        "cbct_shape": cbct_info["shape"],
        "ct_shape": ct_info["shape"],
        "middle_slice_metrics": stats,
    })
