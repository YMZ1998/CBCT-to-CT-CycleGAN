from datetime import datetime
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from training_platform.core.paths import PROJECT_ROOT, ensure_workspace
from training_platform.core.ui import callout, configure_page, render_shell, section_header
from training_platform.core.viewer_payload import build_canvas_payload
from training_platform.core.viewer_static import write_viewer_payload


DEMO_CBCT_PATH = PROJECT_ROOT / "installer" / "result" / "origin_cbct.nii.gz"
DEMO_CT_PATH = PROJECT_ROOT / "installer" / "result" / "predict.nii.gz"
VIEWER_RENDER_VERSION = 8
DEFAULT_WINDOW_MIN = -1350.0
DEFAULT_WINDOW_MAX = 150.0
STATIC_ROOT = PROJECT_ROOT / "training_platform" / "static"
VIEWER_PAYLOAD_ROOT = STATIC_ROOT / "viewer_payloads"
VIEWER_PAYLOAD_KEEP = 3


def _file_stamp(path):
    return int(Path(path).stat().st_mtime_ns)


def _file_modified_text(path):
    return datetime.fromtimestamp(Path(path).stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


@st.cache_resource(show_spinner=False)
def _nifti_volume(path, stamp):
    import nibabel as nib

    image = nib.load(str(path))
    zooms = image.header.get_zooms()[:3]
    spacing = tuple(float(v) for v in zooms) if len(zooms) == 3 else (1.0, 1.0, 1.0)
    return {
        "volume": np.asarray(image.dataobj, dtype=np.float32),
        "shape": tuple(int(v) for v in image.shape[:3]),
        "spacing": spacing,
    }


@st.cache_data(show_spinner=False, max_entries=4)
def _canvas_payload(cbct_path, ct_path, cbct_stamp, ct_stamp, render_version):
    cbct_info = _nifti_volume(cbct_path, cbct_stamp)
    ct_info = _nifti_volume(ct_path, ct_stamp)
    return build_canvas_payload(
        cbct_info["volume"],
        ct_info["volume"],
        spacing=cbct_info["spacing"],
        window_min=DEFAULT_WINDOW_MIN,
        window_max=DEFAULT_WINDOW_MAX,
    )


def _payload_static_url(payload, cbct_stamp, ct_stamp):
    return write_viewer_payload(
        payload,
        cbct_stamp,
        ct_stamp,
        VIEWER_PAYLOAD_ROOT,
        VIEWER_RENDER_VERSION,
        keep=VIEWER_PAYLOAD_KEEP,
    )


def _viewer_component(payload_url, initial_index):
    template = r"""
    <style>
      html, body {
        margin: 0;
        padding: 0;
        background: #eef4fa;
        color: #122036;
        font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
      }
      * { box-sizing: border-box; }
      .viewer {
        width: 100%;
        color: #122036;
      }
      .toolbar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 6px;
        margin-bottom: 8px;
        padding: 7px 9px;
        background: #ffffff;
        border: 1px solid #d7e2ee;
        border-radius: 8px;
        box-shadow: 0 8px 18px rgba(31, 74, 118, 0.06);
      }
      .group {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding-right: 8px;
        border-right: 1px solid #e0e9f4;
      }
      .group:last-child { border-right: 0; }
      .label {
        color: #667589;
        font-size: 12px;
        font-weight: 820;
        white-space: nowrap;
      }
      button, input, select {
        height: 28px;
        border: 1px solid #cfdce9;
        border-radius: 7px;
        background: #ffffff;
        color: #075aaa;
        font-size: 12px;
        font-weight: 820;
      }
      button {
        min-width: 40px;
        padding: 0 8px;
        cursor: pointer;
        user-select: none;
      }
      button:hover { background: #eaf4ff; }
      button.active {
        background: #075aaa;
        border-color: #075aaa;
        color: #ffffff;
      }
      input[type="range"] {
        width: 220px;
        accent-color: #075aaa;
      }
      input[type="number"] {
        width: 66px;
        padding: 0 6px;
        color: #122036;
      }
      #sliceNumber { width: 60px; }
      #sliceStep { width: 48px; }
      #alphaRange { width: 120px; }
      .readout {
        min-width: 60px;
        color: #075aaa;
        text-align: right;
        font-weight: 880;
      }
      .compact-status {
        display: grid;
        grid-template-columns: minmax(260px, 1.3fr) minmax(200px, 0.9fr) repeat(4, minmax(92px, 0.55fr));
        gap: 6px;
        margin-bottom: 8px;
        padding: 7px;
        background: #ffffff;
        border: 1px solid #d7e2ee;
        border-radius: 8px;
        box-shadow: 0 8px 18px rgba(31, 74, 118, 0.06);
      }
      .status-item,
      .metric {
        min-height: 42px;
        padding: 6px 8px;
        background: #fbfdff;
        border: 1px solid #e2ecf6;
        border-radius: 7px;
        overflow: hidden;
      }
      .status-title,
      .metric-label {
        color: #667589;
        font-size: 11px;
        font-weight: 820;
        line-height: 1.15;
      }
      .status-value,
      .metric-value {
        color: #122036;
        font-size: 14px;
        line-height: 1.15;
        font-weight: 840;
        margin-top: 3px;
        white-space: nowrap;
        text-overflow: ellipsis;
        overflow: hidden;
      }
      .metric-value {
        color: #075aaa;
        font-size: 16px;
        font-weight: 880;
      }
      .grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 14px;
      }
      .grid.dual {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
      .grid.dual .optional-panel {
        display: none;
      }
      .panel-title {
        display: flex;
        align-items: center;
        gap: 9px;
        color: #122036;
        font-size: 16px;
        font-weight: 860;
        margin: 0 0 6px 0;
        padding: 0 8px;
      }
      .panel-title svg {
        width: 20px;
        height: 20px;
        color: #075aaa;
      }
      .frame {
        position: relative;
        height: min(66vh, 720px);
        min-height: 540px;
        background: #ffffff;
        border: 1px solid #d7e2ee;
        border-radius: 8px;
        padding: 6px;
        box-shadow: 0 12px 28px rgba(31, 74, 118, 0.08);
        overflow: hidden;
      }
      canvas {
        width: 100%;
        height: 100%;
        display: block;
        background: #050a11;
        cursor: crosshair;
      }
      canvas.pan-mode { cursor: grab; }
      canvas.dragging { cursor: grabbing; }
      .loading {
        min-height: 560px;
        display: grid;
        place-items: center;
        color: #667589;
        background: #ffffff;
        border: 1px solid #d7e2ee;
        border-radius: 8px;
        font-size: 14px;
        font-weight: 820;
      }
      @media (max-width: 1200px) {
        .grid,
        .grid.dual {
          grid-template-columns: 1fr;
        }
        .grid.dual .optional-panel {
          display: block;
        }
        .frame { height: 640px; }
        .compact-status { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      }
    </style>
    <div class="viewer" id="viewer" tabindex="0">
      <div class="loading" id="loading">影像加载中</div>
      <div class="toolbar">
        <div class="group">
          <span class="label">切层</span>
          <button id="first" type="button">首</button>
          <button id="prev" type="button">上</button>
          <input id="sliceRange" type="range" min="0" max="0" step="1" />
          <input id="sliceNumber" type="number" min="1" value="1" />
          <button id="next" type="button">下</button>
          <button id="last" type="button">末</button>
          <span class="label">步</span><input id="sliceStep" type="number" min="1" value="10" />
          <button id="cine" type="button">播放</button>
          <span class="readout" id="sliceReadout"></span>
        </div>
        <div class="group">
          <span class="label">工具</span>
          <button class="tool active" data-tool="pan" type="button">平移</button>
          <button class="tool" data-tool="window" type="button">窗位</button>
          <button class="tool" data-tool="line" type="button">长度</button>
          <button class="tool" data-tool="roi" type="button">ROI</button>
          <button id="undoMeasure" type="button">撤销</button>
          <button id="clearMeasure" type="button">清除</button>
        </div>
        <div class="group">
          <span class="label">窗</span>
          <button class="preset active" data-wl="-600" data-ww="1500" type="button">肺窗</button>
          <button class="preset" data-wl="40" data-ww="400" type="button">软组织</button>
          <button class="preset" data-wl="400" data-ww="1800" type="button">骨窗</button>
          <button id="invert" type="button">反色</button>
          <span class="label">WL</span><input id="wlInput" type="number" step="10" />
          <span class="label">WW</span><input id="wwInput" type="number" min="1" step="10" />
        </div>
        <div class="group">
          <span class="label">视图</span>
          <button id="zoomOut" type="button">-</button>
          <button id="zoomIn" type="button">+</button>
          <button id="actualSize" type="button">1:1</button>
          <button id="fit" type="button">适配</button>
          <button id="resetViewer" type="button">复位</button>
          <button id="flipH" type="button">左右</button>
          <button id="flipV" type="button">上下</button>
          <button id="rotateView" type="button">旋转</button>
          <button id="sync" class="active" type="button">同步</button>
          <select id="viewMode">
            <option value="triple">三联</option>
            <option value="dual">双联</option>
            <option value="blend">融合</option>
          </select>
          <span class="label">融合</span><input id="alphaRange" type="range" min="0" max="1" step="0.05" value="0.5" />
          <span class="label">热图</span><input id="heatInput" type="number" min="1" step="10" />
          <button id="export" type="button">导出</button>
        </div>
      </div>
      <div class="compact-status">
        <div class="status-item">
          <div class="status-title">光标</div>
          <div class="status-value" id="cursorStatus">-</div>
        </div>
        <div class="status-item">
          <div class="status-title">测量</div>
          <div class="status-value" id="measureStatus">-</div>
        </div>
        <div class="metric"><div class="metric-label">SSIM</div><div class="metric-value" id="mSsim"></div></div>
        <div class="metric"><div class="metric-label">MAE HU</div><div class="metric-value" id="mMae"></div></div>
        <div class="metric"><div class="metric-label">RMSE HU</div><div class="metric-value" id="mRmse"></div></div>
        <div class="metric"><div class="metric-label">PSNR dB</div><div class="metric-value" id="mPsnr"></div></div>
      </div>
      <div class="grid" id="panelGrid">
        <div class="panel" data-panel="0">
          <div class="panel-title">__ICON__CBCT</div>
          <div class="frame"><canvas id="canvas0"></canvas></div>
        </div>
        <div class="panel" data-panel="1">
          <div class="panel-title">__ICON__CT</div>
          <div class="frame"><canvas id="canvas1"></canvas></div>
        </div>
        <div class="panel optional-panel" data-panel="2">
          <div class="panel-title" id="thirdTitle">__ICON__Heatmap</div>
          <div class="frame"><canvas id="canvas2"></canvas></div>
        </div>
      </div>
    </div>
    <script>
      (async () => {
        let payload;
        let cbct;
        let ct;
        try {
          const response = await fetch("__PAYLOAD_URL__", { cache: "force-cache" });
          if (!response.ok) throw new Error(`Payload request failed: ${response.status}`);
          payload = await response.json();
          const [cbctResponse, ctResponse] = await Promise.all([
            fetch(payload.cbctUrl, { cache: "force-cache" }),
            fetch(payload.ctUrl, { cache: "force-cache" }),
          ]);
          if (!cbctResponse.ok) throw new Error(`CBCT request failed: ${cbctResponse.status}`);
          if (!ctResponse.ok) throw new Error(`CT request failed: ${ctResponse.status}`);
          const [cbctBuffer, ctBuffer] = await Promise.all([
            cbctResponse.arrayBuffer(),
            ctResponse.arrayBuffer(),
          ]);
          const expectedVoxels = payload.binary?.voxels || (payload.shape.width * payload.shape.height * payload.shape.slices);
          const expectedBytes = expectedVoxels * 2;
          if (cbctBuffer.byteLength !== expectedBytes || ctBuffer.byteLength !== expectedBytes) {
            throw new Error(`Payload size mismatch: expected ${expectedBytes} bytes, got ${cbctBuffer.byteLength}/${ctBuffer.byteLength}`);
          }
          if (payload.binary?.cbctBytes && payload.binary.cbctBytes !== cbctBuffer.byteLength) {
            throw new Error(`CBCT byte length mismatch: ${payload.binary.cbctBytes} != ${cbctBuffer.byteLength}`);
          }
          if (payload.binary?.ctBytes && payload.binary.ctBytes !== ctBuffer.byteLength) {
            throw new Error(`CT byte length mismatch: ${payload.binary.ctBytes} != ${ctBuffer.byteLength}`);
          }
          cbct = new Int16Array(cbctBuffer);
          ct = new Int16Array(ctBuffer);
          if (cbct.length !== expectedVoxels || ct.length !== expectedVoxels) {
            throw new Error(`Voxel count mismatch: expected ${expectedVoxels}, got ${cbct.length}/${ct.length}`);
          }
          document.getElementById("loading").remove();
        } catch (error) {
          const loading = document.getElementById("loading");
          loading.textContent = "影像加载失败";
          loading.title = error.message;
          console.error(error);
          return;
        }
        const initialSlice = __INITIAL__;
        const width = payload.shape.width;
        const height = payload.shape.height;
        const total = payload.shape.slices;
        const spacing = payload.spacing;
        const sliceSize = width * height;
        const canvases = [0, 1, 2].map((index) => document.getElementById(`canvas${index}`));
        const contexts = canvases.map((canvas) => canvas.getContext("2d", { willReadFrequently: false }));
        const offscreen = [0, 1, 2].map(() => {
          const canvas = document.createElement("canvas");
          canvas.width = width;
          canvas.height = height;
          return canvas;
        });
        const offscreenContexts = offscreen.map((canvas) => canvas.getContext("2d", { willReadFrequently: false }));
        const imageCache = [0, 1, 2].map(() => ({ key: null }));
        const drawBoxes = [{}, {}, {}];
        const viewStates = [0, 1, 2].map(() => ({ scale: 1, offsetX: 0, offsetY: 0 }));

        const state = {
          slice: Math.min(Math.max(initialSlice, 0), total - 1),
          wl: payload.window.wl,
          ww: payload.window.ww,
          heatMax: payload.heatMaxHu,
          alpha: 0.5,
          invert: false,
          flipH: false,
          flipV: false,
          rotation: 0,
          sync: true,
          mode: "triple",
          tool: "pan",
          activePanel: 0,
          cursorPoint: null,
          dragging: null,
          measurements: [],
          draft: null,
          cineTimer: null,
        };
        let renderFrame = null;

        const clamp = (value, low, high) => Math.min(Math.max(value, low), high);
        const sliceOffset = () => state.slice * sliceSize;
        const valueAt = (volume, x, y) => volume[sliceOffset() + y * width + x];
        const fmt = (value, digits = 1) => Number.isFinite(value) ? Number(value).toFixed(digits) : "-";
        const targetPanels = (panel) => state.sync ? [0, 1, 2] : [panel];
        const activeView = (panel) => state.sync ? viewStates[0] : viewStates[panel];
        const setActiveView = (panel, updater) => {
          targetPanels(panel).forEach((index) => updater(viewStates[index]));
          if (state.sync) {
            viewStates[1] = { ...viewStates[0] };
            viewStates[2] = { ...viewStates[0] };
          }
        };
        const windowUnit = (hu) => {
          const low = state.wl - state.ww / 2;
          let unit = (hu - low) / Math.max(state.ww, 1);
          unit = clamp(unit, 0, 1);
          return state.invert ? 1 - unit : unit;
        };
        const gray = (hu) => Math.round(windowUnit(hu) * 255);
        const heatStops = [
          [0.0, [2, 8, 23]],
          [0.12, [8, 31, 84]],
          [0.32, [20, 104, 190]],
          [0.52, [22, 184, 210]],
          [0.72, [244, 219, 75]],
          [0.9, [239, 112, 38]],
          [1.0, [203, 39, 43]],
        ];
        function interpolateHeatColor(stops, t) {
          t = clamp(t, 0, 1);
          for (let i = 1; i < stops.length; i += 1) {
            const [rightAt, rightColor] = stops[i];
            const [leftAt, leftColor] = stops[i - 1];
            if (t <= rightAt) {
              const span = Math.max(rightAt - leftAt, 0.001);
              const local = (t - leftAt) / span;
              return leftColor.map((channel, index) => Math.round(channel + (rightColor[index] - channel) * local));
            }
          }
          return stops[stops.length - 1][1];
        }
        const heatColor = (t) => {
          return interpolateHeatColor(heatStops, t);
        };
        function isAirBackground(cbctHu, ctHu) {
          return cbctHu <= -950 && ctHu <= -750;
        }
        const panelKind = (panel) => {
          if (panel === 0) return "cbct";
          if (panel === 1) return "ct";
          return state.mode === "blend" ? "blend" : "heat";
        };

        function makeImageData(kind) {
          const image = new ImageData(width, height);
          const out = image.data;
          const offset = sliceOffset();
          const heatMax = Math.max(state.heatMax, 1);
          for (let i = 0, j = 0; i < sliceSize; i += 1, j += 4) {
            const cbctHu = cbct[offset + i];
            const ctHu = ct[offset + i];
            if (kind === "heat") {
              const [r, g, b] = kind === "heat" && isAirBackground(cbctHu, ctHu)
                ? heatColor(0)
                : heatColor(Math.abs(ctHu - cbctHu) / heatMax);
              out[j] = r; out[j + 1] = g; out[j + 2] = b;
            } else if (kind === "blend") {
              const mixed = Math.round(gray(cbctHu) * (1 - state.alpha) + gray(ctHu) * state.alpha);
              out[j] = mixed; out[j + 1] = mixed; out[j + 2] = mixed;
            } else {
              const v = gray(kind === "cbct" ? cbctHu : ctHu);
              out[j] = v; out[j + 1] = v; out[j + 2] = v;
            }
            out[j + 3] = 255;
          }
          return image;
        }

        function imageCacheKey(kind) {
          return [
            kind,
            state.slice,
            Math.round(state.wl * 10) / 10,
            Math.round(state.ww * 10) / 10,
            Math.round(state.heatMax * 10) / 10,
            Math.round(state.alpha * 100) / 100,
            state.invert ? 1 : 0,
          ].join("|");
        }

        function ensurePanelImage(panel, kind) {
          const key = imageCacheKey(kind);
          const cached = imageCache[panel];
          if (cached.key !== key) {
            offscreenContexts[panel].putImageData(makeImageData(kind), 0, 0);
            cached.key = key;
          }
        }

        function resizeCanvas(canvas) {
          const rect = canvas.getBoundingClientRect();
          const ratio = window.devicePixelRatio || 1;
          const nextWidth = Math.max(1, Math.round(rect.width * ratio));
          const nextHeight = Math.max(1, Math.round(rect.height * ratio));
          if (canvas.width !== nextWidth || canvas.height !== nextHeight) {
            canvas.width = nextWidth;
            canvas.height = nextHeight;
          }
        }

        function normalizedRotation() {
          return ((state.rotation % 360) + 360) % 360;
        }

        function applyOrientationToUnit(u, v) {
          if (state.flipH) u = 1 - u;
          if (state.flipV) v = 1 - v;
          const rotation = normalizedRotation();
          if (rotation === 90) return { u: 1 - v, v: u };
          if (rotation === 180) return { u: 1 - u, v: 1 - v };
          if (rotation === 270) return { u: v, v: 1 - u };
          return { u, v };
        }

        function removeOrientationFromUnit(u, v) {
          const rotation = normalizedRotation();
          if (rotation === 90) {
            [u, v] = [v, 1 - u];
          } else if (rotation === 180) {
            [u, v] = [1 - u, 1 - v];
          } else if (rotation === 270) {
            [u, v] = [1 - v, u];
          }
          if (state.flipV) v = 1 - v;
          if (state.flipH) u = 1 - u;
          return { u, v };
        }

        function pointToCanvas(point, box) {
          const mapped = applyOrientationToUnit((point.x + 0.5) / width, (point.y + 0.5) / height);
          return {
            x: box.x + mapped.u * box.w,
            y: box.y + mapped.v * box.h,
          };
        }

        function imagePoint(panel, event) {
          const canvas = canvases[panel];
          const rect = canvas.getBoundingClientRect();
          const ratio = canvas.width / Math.max(rect.width, 1);
          const x = (event.clientX - rect.left) * ratio;
          const y = (event.clientY - rect.top) * ratio;
          const box = drawBoxes[panel];
          const orientedU = (x - box.x) / box.w;
          const orientedV = (y - box.y) / box.h;
          if (orientedU < 0 || orientedV < 0 || orientedU > 1 || orientedV > 1) return null;
          const source = removeOrientationFromUnit(orientedU, orientedV);
          const px = Math.floor(clamp(source.u, 0, 0.999999) * width);
          const py = Math.floor(clamp(source.v, 0, 0.999999) * height);
          if (px < 0 || py < 0 || px >= width || py >= height) return null;
          return { x: px, y: py, canvasX: x, canvasY: y };
        }

        function applyOrientationTransform(ctx, box) {
          ctx.translate(box.x + box.w / 2, box.y + box.h / 2);
          ctx.rotate(normalizedRotation() * Math.PI / 180);
          ctx.scale(state.flipH ? -1 : 1, state.flipV ? -1 : 1);
          ctx.translate(-box.w / 2, -box.h / 2);
        }

        function drawOrientation(ctx, canvas, box) {
          const anchors = {
            A: pointToCanvas({ x: (width - 1) / 2, y: 0 }, box),
            P: pointToCanvas({ x: (width - 1) / 2, y: height - 1 }, box),
            R: pointToCanvas({ x: 0, y: (height - 1) / 2 }, box),
            L: pointToCanvas({ x: width - 1, y: (height - 1) / 2 }, box),
          };
          ctx.save();
          ctx.fillStyle = "rgba(240,247,255,0.92)";
          ctx.font = "bold 15px Segoe UI, Arial";
          ctx.fillText("A", clamp(anchors.A.x - 5, box.x + 8, box.x + box.w - 18), clamp(anchors.A.y + 16, box.y + 18, box.y + box.h - 8));
          ctx.fillText("P", clamp(anchors.P.x - 5, box.x + 8, box.x + box.w - 18), clamp(anchors.P.y - 8, box.y + 18, box.y + box.h - 8));
          ctx.fillText("R", clamp(anchors.R.x + 8, box.x + 10, box.x + box.w - 18), clamp(anchors.R.y, box.y + 18, box.y + box.h - 8));
          ctx.fillText("L", clamp(anchors.L.x - 16, box.x + 10, box.x + box.w - 18), clamp(anchors.L.y, box.y + 18, box.y + box.h - 8));
          ctx.restore();
        }

        function drawHeatLegend(ctx, canvas) {
          if (state.mode === "dual") return;
          const x = canvas.width - 30;
          const y = 92;
          const h = 138;
          const [lowR, lowG, lowB] = heatColor(0);
          for (let i = 0; i < h; i += 1) {
            const [r, g, b] = heatColor(1 - i / h);
            ctx.strokeStyle = `rgb(${r},${g},${b})`;
            ctx.beginPath();
            ctx.moveTo(x, y + i);
            ctx.lineTo(x + 12, y + i);
            ctx.stroke();
          }
          ctx.fillStyle = "#f4f8ff";
          ctx.font = "bold 12px Segoe UI, Arial";
          ctx.fillText("高", x - 2, y - 12);
          ctx.fillStyle = `rgb(${lowR},${lowG},${lowB})`;
          ctx.fillRect(x, y + h + 4, 12, 2);
          ctx.fillStyle = "#f4f8ff";
          ctx.fillText("低", x - 2, y + h + 18);
        }

        function drawCrosshair(ctx, panel, box) {
          const point = state.cursorPoint;
          if (!point || !box) return;
          const mapped = pointToCanvas(point, box);
          const x = mapped.x;
          const y = mapped.y;
          if (x < box.x || x > box.x + box.w || y < box.y || y > box.y + box.h) return;

          ctx.save();
          ctx.strokeStyle = panel === state.activePanel ? "rgba(56,189,248,0.92)" : "rgba(226,245,255,0.72)";
          ctx.lineWidth = panel === state.activePanel ? 1.5 : 1;
          ctx.setLineDash([5, 5]);
          ctx.beginPath();
          ctx.moveTo(box.x, y);
          ctx.lineTo(box.x + box.w, y);
          ctx.moveTo(x, box.y);
          ctx.lineTo(x, box.y + box.h);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = "rgba(56,189,248,0.95)";
          ctx.beginPath();
          ctx.arc(x, y, 3, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }

        function lineLengthMm(measure) {
          const dx = (measure.end.x - measure.start.x) * spacing.x;
          const dy = (measure.end.y - measure.start.y) * spacing.y;
          return Math.sqrt(dx * dx + dy * dy);
        }

        function measurementLabel(measure) {
          if (!measure) return "";
          if (measure.type === "line") return `${fmt(lineLengthMm(measure), 2)} mm`;
          if (measure.type === "roi") {
            const summary = roiSummary(measure.start, measure.end);
            if (!summary) return "ROI";
            return `ROI ${summary.cols}x${summary.rows} | Δ ${fmt(summary.meanDelta)} HU`;
          }
          return "";
        }

        function drawMeasurementLabel(ctx, label, x, y, draft = false) {
          if (!label) return;
          ctx.save();
          ctx.font = "bold 13px Segoe UI, Arial";
          const paddingX = 7;
          const paddingY = 4;
          const metrics = ctx.measureText(label);
          const w = metrics.width + paddingX * 2;
          const h = 22;
          const left = clamp(x + 8, 4, ctx.canvas.width - w - 4);
          const top = clamp(y - h - 8, 4, ctx.canvas.height - h - 4);
          ctx.fillStyle = draft ? "rgba(120,53,15,0.88)" : "rgba(7,18,33,0.86)";
          ctx.strokeStyle = draft ? "rgba(251,191,36,0.9)" : "rgba(148,221,255,0.9)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(left, top, w, h, 5);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = "#f8fbff";
          ctx.fillText(label, left + paddingX, top + h - paddingY - 3);
          ctx.restore();
        }

        function drawMeasurement(ctx, panel, measure, draft = false) {
          if (!measure || measure.slice !== state.slice) return;
          const box = drawBoxes[panel];
          const sx = (pt) => pointToCanvas(pt, box).x;
          const sy = (pt) => pointToCanvas(pt, box).y;
          let labelX = sx(measure.end);
          let labelY = sy(measure.end);
          ctx.save();
          ctx.strokeStyle = draft ? "#f59e0b" : "#4ade80";
          ctx.fillStyle = ctx.strokeStyle;
          ctx.lineWidth = 2;
          if (measure.type === "line") {
            ctx.beginPath();
            ctx.moveTo(sx(measure.start), sy(measure.start));
            ctx.lineTo(sx(measure.end), sy(measure.end));
            ctx.stroke();
            labelX = (sx(measure.start) + sx(measure.end)) / 2;
            labelY = (sy(measure.start) + sy(measure.end)) / 2;
          } else if (measure.type === "roi") {
            const x = Math.min(sx(measure.start), sx(measure.end));
            const y = Math.min(sy(measure.start), sy(measure.end));
            const w = Math.abs(sx(measure.end) - sx(measure.start));
            const h = Math.abs(sy(measure.end) - sy(measure.start));
            ctx.strokeRect(x, y, w, h);
            labelX = x;
            labelY = y;
          }
          const label = measure.label || measurementLabel(measure);
          drawMeasurementLabel(ctx, label, labelX, labelY, draft);
          ctx.restore();
        }

        function drawPanel(panel) {
          const canvas = canvases[panel];
          resizeCanvas(canvas);
          const ctx = contexts[panel];
          const kind = panelKind(panel);
          ensurePanelImage(panel, kind);
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          ctx.fillStyle = "#050a11";
          ctx.fillRect(0, 0, canvas.width, canvas.height);

          const view = activeView(panel);
          const base = Math.min(canvas.width / width, canvas.height / height);
          const drawW = width * base * view.scale;
          const drawH = height * base * view.scale;
          const x = (canvas.width - drawW) / 2 + view.offsetX;
          const y = (canvas.height - drawH) / 2 + view.offsetY;
          drawBoxes[panel] = { x, y, w: drawW, h: drawH };
          ctx.imageSmoothingEnabled = view.scale < 2.2;
          ctx.save();
          applyOrientationTransform(ctx, drawBoxes[panel]);
          ctx.drawImage(offscreen[panel], 0, 0, drawW, drawH);
          ctx.restore();

          drawOrientation(ctx, canvas, drawBoxes[panel]);
          if (kind === "heat") drawHeatLegend(ctx, canvas);
          drawCrosshair(ctx, panel, drawBoxes[panel]);
          state.measurements.forEach((measure) => drawMeasurement(ctx, panel, measure, false));
          if (state.draft) drawMeasurement(ctx, panel, state.draft, true);
        }

        function updateMetrics() {
          const row = payload.sliceStats[state.slice] || {};
          document.getElementById("mSsim").textContent = fmt(row.ssim, 3);
          document.getElementById("mMae").textContent = fmt(row.mae_hu, 1);
          document.getElementById("mRmse").textContent = fmt(row.rmse_hu, 1);
          document.getElementById("mPsnr").textContent = fmt(row.psnr_db, 1);
        }

        function updateControls() {
          document.getElementById("sliceRange").max = total - 1;
          document.getElementById("sliceRange").value = state.slice;
          document.getElementById("sliceNumber").max = total;
          document.getElementById("sliceNumber").value = state.slice + 1;
          document.getElementById("sliceReadout").textContent = `${state.slice + 1}/${total}`;
          document.getElementById("wlInput").value = Math.round(state.wl);
          document.getElementById("wwInput").value = Math.round(state.ww);
          document.getElementById("heatInput").value = Math.round(state.heatMax);
          document.getElementById("alphaRange").value = state.alpha;
          document.getElementById("sync").classList.toggle("active", state.sync);
          document.getElementById("invert").classList.toggle("active", state.invert);
          document.getElementById("flipH").classList.toggle("active", state.flipH);
          document.getElementById("flipV").classList.toggle("active", state.flipV);
          document.getElementById("rotateView").classList.toggle("active", state.rotation !== 0);
          document.getElementById("rotateView").textContent = state.rotation ? `旋转${state.rotation}°` : "旋转";
          document.getElementById("viewMode").value = state.mode;
          document.querySelectorAll(".preset").forEach((item) => {
            item.classList.toggle("active", Number(item.dataset.wl) === state.wl && Number(item.dataset.ww) === state.ww);
          });
          const layerIcon = document.querySelector(".panel-title svg").outerHTML;
          document.getElementById("thirdTitle").innerHTML = layerIcon + (state.mode === "blend" ? "Fusion" : "Heatmap");
          document.getElementById("panelGrid").classList.toggle("dual", state.mode === "dual");
          canvases.forEach((canvas) => canvas.classList.toggle("pan-mode", state.tool === "pan"));
        }

        function renderImmediate() {
          updateControls();
          updateMetrics();
          drawPanel(0);
          drawPanel(1);
          drawPanel(2);
        }

        function renderAll() {
          if (renderFrame !== null) return;
          renderFrame = requestAnimationFrame(() => {
            renderFrame = null;
            renderImmediate();
          });
        }

        function renderNow() {
          if (renderFrame !== null) {
            cancelAnimationFrame(renderFrame);
            renderFrame = null;
          }
          renderImmediate();
        }

        function setSlice(index) {
          state.slice = clamp(index, 0, total - 1);
          state.draft = null;
          renderAll();
        }

        function stepSlice(delta) {
          setSlice(state.slice + delta);
        }

        function sliceStep() {
          return clamp(Number(document.getElementById("sliceStep").value) || 10, 1, Math.max(total - 1, 1));
        }

        function zoom(panel, factor) {
          setActiveView(panel, (view) => {
            view.scale = clamp(view.scale * factor, 0.5, 12);
            if (view.scale <= 1.01) {
              view.scale = 1;
              view.offsetX = 0;
              view.offsetY = 0;
            }
          });
          renderAll();
        }

        function resetView(panel, actual = false) {
          setActiveView(panel, (view) => {
            const canvas = canvases[panel];
            const fitScale = Math.min(canvas.width / width, canvas.height / height);
            view.scale = actual ? Math.max(0.5, Math.min(12, 1 / Math.max(fitScale, 0.001))) : 1;
            view.offsetX = 0;
            view.offsetY = 0;
          });
          renderAll();
        }

        function resetViewerState() {
          if (state.cineTimer) {
            clearInterval(state.cineTimer);
            state.cineTimer = null;
            document.getElementById("cine").textContent = "播放";
          }
          state.slice = initialSlice;
          state.wl = payload.window.wl;
          state.ww = payload.window.ww;
          state.heatMax = payload.heatMaxHu;
          state.alpha = 0.5;
          state.invert = false;
          state.flipH = false;
          state.flipV = false;
          state.rotation = 0;
          state.sync = true;
          state.mode = "triple";
          state.activePanel = 0;
          state.measurements = [];
          state.draft = null;
          state.dragging = null;
          state.cursorPoint = null;
          document.getElementById("cursorStatus").textContent = "-";
          document.getElementById("measureStatus").textContent = "-";
          viewStates.forEach((view) => {
            view.scale = 1;
            view.offsetX = 0;
            view.offsetY = 0;
          });
          setTool("pan");
        }

        function setTool(tool) {
          state.tool = tool;
          document.querySelectorAll(".tool").forEach((button) => button.classList.toggle("active", button.dataset.tool === tool));
          renderAll();
        }

        function roiSummary(start, end) {
          const left = clamp(Math.min(start.x, end.x), 0, width - 1);
          const right = clamp(Math.max(start.x, end.x), 0, width - 1);
          const top = clamp(Math.min(start.y, end.y), 0, height - 1);
          const bottom = clamp(Math.max(start.y, end.y), 0, height - 1);
          const values = [];
          for (let y = top; y <= bottom; y += 1) {
            for (let x = left; x <= right; x += 1) {
              values.push([valueAt(cbct, x, y), valueAt(ct, x, y)]);
            }
          }
          if (!values.length) return null;
          const cbctValues = values.map((v) => v[0]);
          const ctValues = values.map((v) => v[1]);
          const mean = (items) => items.reduce((sum, value) => sum + value, 0) / items.length;
          const std = (items, m) => Math.sqrt(items.reduce((sum, value) => sum + (value - m) ** 2, 0) / items.length);
          const cbctMean = mean(cbctValues);
          const ctMean = mean(ctValues);
          return {
            cols: right - left + 1,
            rows: bottom - top + 1,
            cbctMean,
            ctMean,
            cbctStd: std(cbctValues, cbctMean),
            ctStd: std(ctValues, ctMean),
            meanDelta: ctMean - cbctMean,
          };
        }

        function roiStats(start, end) {
          const summary = roiSummary(start, end);
          if (!summary) return "-";
          return `ROI ${summary.cols}x${summary.rows} | CBCT ${fmt(summary.cbctMean)}±${fmt(summary.cbctStd)} HU | CT ${fmt(summary.ctMean)}±${fmt(summary.ctStd)} HU | Δ ${fmt(summary.meanDelta)} HU`;
        }

        function isMeaningfulMeasure(measure) {
          if (!measure) return false;
          if (measure.type === "line") return lineLengthMm(measure) > 0;
          if (measure.type === "roi") {
            const summary = roiSummary(measure.start, measure.end);
            return Boolean(summary && summary.cols * summary.rows > 1);
          }
          return false;
        }

        function finalizeMeasure(measure) {
          if (!measure) return;
          if (!isMeaningfulMeasure(measure)) {
            state.draft = null;
            renderAll();
            return;
          }
          const label = measurementLabel(measure);
          let status = label;
          if (measure.type === "line") {
            status = `长度 ${label}`;
          } else if (measure.type === "roi") {
            status = roiStats(measure.start, measure.end);
          }
          measure.label = label;
          measure.status = status;
          document.getElementById("measureStatus").textContent = status;
          state.measurements.push(measure);
          state.draft = null;
        }

        function undoMeasurement() {
          state.measurements.pop();
          state.draft = null;
          const last = state.measurements[state.measurements.length - 1];
          document.getElementById("measureStatus").textContent = last ? (last.status || last.label || "-") : "-";
          renderAll();
        }

        function updateCursor(point) {
          if (!point) {
            const hadCursor = state.cursorPoint !== null;
            state.cursorPoint = null;
            document.getElementById("cursorStatus").textContent = "-";
            if (hadCursor) renderAll();
            return;
          }
          const samePoint = state.cursorPoint && state.cursorPoint.x === point.x && state.cursorPoint.y === point.y;
          if (!samePoint) {
            state.cursorPoint = point;
            renderAll();
          }
          const cbctHu = valueAt(cbct, point.x, point.y);
          const ctHu = valueAt(ct, point.x, point.y);
          document.getElementById("cursorStatus").textContent =
            `X ${point.x}  Y ${point.y}  Z ${state.slice + 1} | CBCT ${cbctHu} HU | CT ${ctHu} HU | Δ ${ctHu - cbctHu} HU`;
        }

        function exportCurrent() {
          renderNow();
          const canvas = document.createElement("canvas");
          canvas.width = 1800;
          canvas.height = 620;
          const ctx = canvas.getContext("2d");
          ctx.fillStyle = "#eef4fa";
          ctx.fillRect(0, 0, canvas.width, canvas.height);
          const labels = ["CBCT", "CT", state.mode === "blend" ? "Fusion" : "Heatmap"];
          canvases.forEach((source, index) => {
            const x = index * 600 + 12;
            ctx.fillStyle = "#122036";
            ctx.font = "bold 22px Segoe UI, Arial";
            ctx.fillText(labels[index], x, 30);
            ctx.drawImage(source, x, 48, 576, 540);
          });
          const link = document.createElement("a");
          link.download = `compare-slice-${state.slice + 1}.png`;
          link.href = canvas.toDataURL("image/png");
          link.click();
        }

        document.getElementById("first").addEventListener("click", () => setSlice(0));
        document.getElementById("prev").addEventListener("click", () => stepSlice(-1));
        document.getElementById("next").addEventListener("click", () => stepSlice(1));
        document.getElementById("last").addEventListener("click", () => setSlice(total - 1));
        document.getElementById("sliceRange").addEventListener("input", (event) => {
          setSlice(Number(event.target.value));
        });
        document.getElementById("sliceNumber").addEventListener("change", (event) => {
          setSlice(Number(event.target.value) - 1);
        });
        document.getElementById("cine").addEventListener("click", (event) => {
          if (state.cineTimer) {
            clearInterval(state.cineTimer);
            state.cineTimer = null;
            event.target.textContent = "播放";
          } else {
            state.cineTimer = setInterval(() => {
              state.slice = (state.slice + 1) % total;
              renderAll();
            }, 120);
            event.target.textContent = "暂停";
          }
        });
        document.querySelectorAll(".tool").forEach((button) => button.addEventListener("click", () => setTool(button.dataset.tool)));
        document.querySelectorAll(".preset").forEach((button) => button.addEventListener("click", () => {
          state.wl = Number(button.dataset.wl);
          state.ww = Number(button.dataset.ww);
          document.querySelectorAll(".preset").forEach((item) => item.classList.toggle("active", item === button));
          renderAll();
        }));
        document.getElementById("wlInput").addEventListener("change", (event) => { state.wl = Number(event.target.value); renderAll(); });
        document.getElementById("wwInput").addEventListener("change", (event) => { state.ww = Math.max(1, Number(event.target.value)); renderAll(); });
        document.getElementById("heatInput").addEventListener("change", (event) => { state.heatMax = Math.max(1, Number(event.target.value)); renderAll(); });
        document.getElementById("alphaRange").addEventListener("input", (event) => { state.alpha = Number(event.target.value); renderAll(); });
        document.getElementById("invert").addEventListener("click", () => { state.invert = !state.invert; renderAll(); });
        document.getElementById("flipH").addEventListener("click", () => { state.flipH = !state.flipH; renderAll(); });
        document.getElementById("flipV").addEventListener("click", () => { state.flipV = !state.flipV; renderAll(); });
        document.getElementById("rotateView").addEventListener("click", () => { state.rotation = (state.rotation + 90) % 360; renderAll(); });
        document.getElementById("sync").addEventListener("click", () => { state.sync = !state.sync; renderAll(); });
        document.getElementById("viewMode").addEventListener("change", (event) => { state.mode = event.target.value; renderAll(); });
        document.getElementById("zoomIn").addEventListener("click", () => zoom(state.activePanel, 1.2));
        document.getElementById("zoomOut").addEventListener("click", () => zoom(state.activePanel, 1 / 1.2));
        document.getElementById("fit").addEventListener("click", () => resetView(state.activePanel, false));
        document.getElementById("actualSize").addEventListener("click", () => resetView(state.activePanel, true));
        document.getElementById("resetViewer").addEventListener("click", resetViewerState);
        document.getElementById("undoMeasure").addEventListener("click", undoMeasurement);
        document.getElementById("clearMeasure").addEventListener("click", () => {
          state.measurements = [];
          state.draft = null;
          document.getElementById("measureStatus").textContent = "-";
          renderAll();
        });
        document.getElementById("export").addEventListener("click", exportCurrent);

        canvases.forEach((canvas, panel) => {
          canvas.addEventListener("contextmenu", (event) => event.preventDefault());
          canvas.addEventListener("wheel", (event) => {
            event.preventDefault();
            if (event.ctrlKey) zoom(panel, event.deltaY < 0 ? 1.12 : 1 / 1.12);
            else stepSlice(event.deltaY > 0 ? 1 : -1);
          }, { passive: false });
          canvas.addEventListener("pointerdown", (event) => {
            state.activePanel = panel;
            const point = imagePoint(panel, event);
            state.dragging = {
              panel,
              x: event.clientX,
              y: event.clientY,
              startPoint: point,
              startViews: viewStates.map((view) => ({ ...view })),
              startWl: state.wl,
              startWw: state.ww,
              forcedWindow: event.button === 2,
            };
            canvas.setPointerCapture(event.pointerId);
            canvas.classList.add("dragging");
            if (point && (state.tool === "line" || state.tool === "roi")) {
              state.draft = { type: state.tool, start: point, end: point, slice: state.slice };
            }
            document.getElementById("viewer").focus();
          });
          canvas.addEventListener("pointermove", (event) => {
            const point = imagePoint(panel, event);
            updateCursor(point);
            if (!state.dragging) return;
            const dx = event.clientX - state.dragging.x;
            const dy = event.clientY - state.dragging.y;
            if (state.dragging.forcedWindow || state.tool === "window") {
              state.wl = state.dragging.startWl + dx * 2;
              state.ww = Math.max(1, state.dragging.startWw - dy * 4);
              renderAll();
              return;
            }
            if (state.tool === "pan") {
              targetPanels(panel).forEach((index) => {
                viewStates[index].offsetX = state.dragging.startViews[index].offsetX + dx * (window.devicePixelRatio || 1);
                viewStates[index].offsetY = state.dragging.startViews[index].offsetY + dy * (window.devicePixelRatio || 1);
              });
              renderAll();
              return;
            }
            if (point && state.draft && (state.tool === "line" || state.tool === "roi")) {
              state.draft.end = point;
              renderAll();
            }
          });
          canvas.addEventListener("pointerleave", () => updateCursor(null));
          canvas.addEventListener("pointerup", () => {
            if (state.draft) finalizeMeasure(state.draft);
            state.dragging = null;
            canvas.classList.remove("dragging");
            renderAll();
          });
          canvas.addEventListener("dblclick", () => resetView(panel, false));
        });

        document.getElementById("viewer").addEventListener("keydown", (event) => {
          if (["ArrowRight", "ArrowDown"].includes(event.key)) { event.preventDefault(); stepSlice(1); }
          if (["ArrowLeft", "ArrowUp"].includes(event.key)) { event.preventDefault(); stepSlice(-1); }
          if (event.key === "PageDown") { event.preventDefault(); stepSlice(sliceStep()); }
          if (event.key === "PageUp") { event.preventDefault(); stepSlice(-sliceStep()); }
          if (event.key === "Home") { event.preventDefault(); setSlice(0); }
          if (event.key === "End") { event.preventDefault(); setSlice(total - 1); }
          if (event.key === "+" || event.key === "=") { event.preventDefault(); zoom(state.activePanel, 1.2); }
          if (event.key === "-") { event.preventDefault(); zoom(state.activePanel, 1 / 1.2); }
          if (event.key === "0") { event.preventDefault(); resetView(state.activePanel, false); }
          if (event.key.toLowerCase() === "d") { event.preventDefault(); resetViewerState(); }
          if (event.key.toLowerCase() === "h") { event.preventDefault(); state.flipH = !state.flipH; renderAll(); }
          if (event.key.toLowerCase() === "v") { event.preventDefault(); state.flipV = !state.flipV; renderAll(); }
          if (event.key.toLowerCase() === "o") { event.preventDefault(); state.rotation = (state.rotation + 90) % 360; renderAll(); }
          if (event.key === "Backspace" || event.key === "Delete") { event.preventDefault(); undoMeasurement(); }
          if (event.key.toLowerCase() === "w") { event.preventDefault(); setTool("window"); }
          if (event.key.toLowerCase() === "p") { event.preventDefault(); setTool("pan"); }
          if (event.key.toLowerCase() === "l") { event.preventDefault(); setTool("line"); }
          if (event.key.toLowerCase() === "r") { event.preventDefault(); setTool("roi"); }
        });
        window.addEventListener("resize", renderAll);
        renderNow();
      })();
    </script>
    """
    html = (
        template.replace("__PAYLOAD_URL__", payload_url)
        .replace("__INITIAL__", str(initial_index))
        .replace("__ICON__", _viewer_icon())
    )
    components.html(html, height=900, scrolling=False)


def _viewer_icon():
    return (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">'
        '<path d="M12 3 4 7l8 4 8-4-8-4Z"></path>'
        '<path d="m4 12 8 4 8-4"></path>'
        '<path d="m4 17 8 4 8-4"></path>'
        "</svg>"
    )


def _compact_detail_strip(items):
    cells = []
    for label, value in items:
        cells.append(
            (
                '<div class="compare-detail">'
                f'<span>{escape(str(label))}</span>'
                f'<strong>{escape(str(value))}</strong>'
                '</div>'
            )
        )
    st.markdown(
        (
            "<style>"
            ".compare-detail-strip{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));"
            "gap:1px;overflow:hidden;border:1px solid var(--platform-border);border-radius:8px;"
            "background:var(--platform-border);box-shadow:0 10px 22px rgba(27,52,82,.08);"
            "margin:6px 0 10px 0}"
            ".compare-detail{background:#fff;padding:8px 10px;min-height:48px}"
            ".compare-detail span{display:block;color:var(--platform-muted);font-size:.74rem;font-weight:760;"
            "line-height:1.1;margin-bottom:4px}"
            ".compare-detail strong{display:block;color:var(--platform-ink);font-size:.9rem;font-weight:820;"
            "line-height:1.1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
            "@media(max-width:1400px){.compare-detail-strip{grid-template-columns:repeat(4,minmax(0,1fr));}}"
            "@media(max-width:760px){.compare-detail-strip{grid-template-columns:repeat(2,minmax(0,1fr));}}"
            "</style>"
            f'<div class="compare-detail-strip">{"".join(cells)}</div>'
        ),
        unsafe_allow_html=True,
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

payload = _canvas_payload(str(DEMO_CBCT_PATH), str(DEMO_CT_PATH), cbct_stamp, ct_stamp, VIEWER_RENDER_VERSION)
payload_url = _payload_static_url(payload, cbct_stamp, ct_stamp)
initial_index = int(payload["shape"]["slices"] // 2)
volume_stats = payload["volumeStats"]

_compact_detail_strip(
    [
        ("CBCT", DEMO_CBCT_PATH.name),
        ("CT", DEMO_CT_PATH.name),
        ("尺寸", " x ".join(map(str, cbct_info["shape"]))),
        ("切片", payload["shape"]["slices"]),
        ("Spacing", f"{payload['spacing']['x']:.3f} / {payload['spacing']['y']:.3f} / {payload['spacing']['z']:.3f}"),
        ("更新", _file_modified_text(DEMO_CT_PATH)),
        ("SSIM", f"{volume_stats['ssim']:.3f}"),
        ("MAE HU", f"{volume_stats['mae_hu']:.1f}"),
    ]
)

section_header("影像对比")
_viewer_component(payload_url, initial_index)
