from pathlib import Path

import pandas as pd
import streamlit as st

from training_platform.core import jobs
from training_platform.core.datasets import scan_datasets
from training_platform.core.onnx_export import build_export_job
from training_platform.core.preview import generate_run_preview
from training_platform.core.store import load_state
from training_platform.core.ui import callout, configure_page, metric_cards, page_header, render_shell, run_row, section_header


configure_page("Artifacts")
render_shell("Artifacts")
jobs.refresh_jobs()
datasets = scan_datasets(update_registry=True)
state = load_state()

page_header(
    "模型产物",
    "管理训练 checkpoint、预览图和 ONNX 导出文件。",
)

experiments = state["experiments"]
if not experiments:
    callout("暂无已登记实验，请先完成一次训练配置。")
    st.stop()

run_id = st.selectbox("实验", sorted(experiments.keys(), reverse=True))
experiment = experiments[run_id]
run_dir = Path(experiment["run_dir"])

section_header("Checkpoint", "当前实验生成的模型权重文件。")
checkpoint_names = ["latest.pth", "netG_A2B.pth", "netG_B2A.pth", "netD_A.pth", "netD_B.pth"]
artifact_labels = {
    "latest.pth": "最新模型",
    "netG_A2B.pth": "CBCT→CT 生成器",
    "netG_B2A.pth": "CT→CBCT 生成器",
    "netD_A.pth": "CBCT 判别器",
    "netD_B.pth": "CT 判别器",
}
rows = []
diagnostic_rows = []
for name in checkpoint_names:
    path = run_dir / name
    rows.append({
        "file": name,
        "exists": path.exists(),
        "size_mb": round(path.stat().st_size / 1024 / 1024, 2) if path.exists() else None,
    })
    diagnostic_rows.append({
        "file": name,
        "exists": path.exists(),
        "size_mb": round(path.stat().st_size / 1024 / 1024, 2) if path.exists() else None,
        "location": str(path),
    })
metric_cards([
    {"label": "实验", "value": run_id[:18], "help": "当前选择", "accent": "#2563eb"},
    {"label": "权重文件", "value": sum(1 for row in rows if row["exists"]), "help": "可用 checkpoint", "accent": "#0f9f95"},
    {"label": "预览图", "value": len(list((run_dir / "preview").glob("*.png"))) if (run_dir / "preview").exists() else 0, "help": "生成样例", "accent": "#7c3aed"},
    {"label": "ONNX", "value": len(list((run_dir / "export").glob("*.onnx"))) if (run_dir / "export").exists() else 0, "help": "导出文件", "accent": "#b54708"},
])

for row in rows:
    status = "completed" if row["exists"] else "stopped"
    size_text = f"{row['size_mb']} MB" if row["size_mb"] is not None else "未生成"
    run_row(artifact_labels.get(row["file"], "模型权重"), f"类型 模型权重 · 大小 {size_text}", status=status)

with st.expander("产物诊断"):
    st.dataframe(pd.DataFrame(diagnostic_rows), width="stretch", hide_index=True)

dataset_id = experiment["config"].get("dataset_id")
dataset = next((item for item in datasets if item["id"] == dataset_id), None)

section_header("模型预览", "生成 real_A、fake_B、real_B 对照图，便于快速检查训练效果。")
if dataset is None:
    st.warning("未找到该实验对应的数据集记录，请先刷新数据管理页面。")
else:
    col1, col2, col3 = st.columns(3)
    count = col1.number_input("预览数量", min_value=1, max_value=8, value=3, step=1)
    device = col2.selectbox("设备", ["auto", "cpu", "cuda"], index=0)
    if col3.button("生成预览", type="primary", width="stretch"):
        try:
            with st.spinner("正在生成模型预览..."):
                saved = generate_run_preview(experiment, dataset, count=int(count), device=device)
            st.success(f"已生成 {len(saved)} 张预览图。")
        except Exception as exc:
            st.error(str(exc))

preview_dir = run_dir / "preview"
if preview_dir.exists():
    previews = sorted(preview_dir.glob("*.png"))
    if previews:
        st.image([str(path) for path in previews], caption=[path.name for path in previews], width="stretch")
    else:
        callout("暂无预览图。")

section_header("ONNX 导出", "将 netG_A2B.pth 导出为安装端可使用的 ONNX 模型。")
export_device = st.selectbox("导出设备", ["cpu", "auto", "cuda"], index=0)
command, output_path = build_export_job(experiment, conda_env="MIR", device=export_device)
if st.button("开始 ONNX 导出", type="primary"):
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        job = jobs.start_job(
            "onnx",
            f"Export ONNX {run_id}",
            command,
            run_dir,
            "onnx_export.log",
            metadata={"run_id": run_id, "output_path": str(output_path)},
            job_id=f"onnx-{run_id}",
        )
        st.success(f"ONNX 导出任务已启动：{job['id']}")
    except Exception as exc:
        st.error(str(exc))

export_dir = run_dir / "export"
if export_dir.exists():
    onnx_files = sorted(export_dir.glob("*.onnx"))
    if onnx_files:
        st.markdown("### 已导出 ONNX")
        onnx_rows = [{
            "模型文件": path.name,
            "大小 MB": round(path.stat().st_size / 1024 / 1024, 2),
        } for path in onnx_files]
        st.dataframe(pd.DataFrame(onnx_rows), width="stretch", hide_index=True)
        with st.expander("ONNX 诊断"):
            st.dataframe(pd.DataFrame([{
                "file": path.name,
                "size_mb": round(path.stat().st_size / 1024 / 1024, 2),
                "location": str(path),
            } for path in onnx_files]), width="stretch", hide_index=True)
