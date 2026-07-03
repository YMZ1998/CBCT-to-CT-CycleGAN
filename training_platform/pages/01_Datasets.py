from pathlib import Path

import pandas as pd
import streamlit as st

from training_platform.core import jobs
from training_platform.core.commands import build_prepare_command, quote_command
from training_platform.core.datasets import make_qc_preview, scan_datasets
from training_platform.core.paths import WORKSPACE_RUNS, display_path, ensure_workspace
from training_platform.core.schemas import make_id, slugify
from training_platform.core.ui import callout, configure_page, metric_cards, page_header, render_shell, section_header


configure_page("Datasets")
render_shell("Datasets")
ensure_workspace()
jobs.refresh_jobs()

page_header(
    "数据管理",
    "登记已处理数据集，检查 CBCT/CT 配对质量，并启动 synthRAD Task2 预处理。",
)

if st.button("刷新数据登记", width="content"):
    st.toast("数据登记已刷新")

datasets = scan_datasets(update_registry=True)

rows = []
for dataset in datasets:
    counts = dataset["counts"]
    rows.append({
        "id": dataset["id"],
        "name": dataset["name"],
        "source": dataset["source"],
        "anatomy": dataset["anatomy"],
        "size": dataset["size"],
        "train/A": counts.get("train/A", 0),
        "train/B": counts.get("train/B", 0),
        "test/A": counts.get("test/A", 0),
        "test/B": counts.get("test/B", 0),
        "path": display_path(dataset["path"]),
    })

total_train_pairs = sum(min(item["counts"].get("train/A", 0), item["counts"].get("train/B", 0)) for item in datasets)
total_test_pairs = sum(min(item["counts"].get("test/A", 0), item["counts"].get("test/B", 0)) for item in datasets)
metric_cards([
    {"label": "数据集", "value": len(datasets), "help": "项目 + 平台", "accent": "#2563eb"},
    {"label": "训练配对", "value": f"{total_train_pairs:,}", "help": "可用于训练", "accent": "#0f9f95"},
    {"label": "测试配对", "value": f"{total_test_pairs:,}", "help": "可用于验证", "accent": "#7c3aed"},
    {"label": "格式", "value": "NPY", "help": "train/A train/B", "accent": "#b54708"},
])

section_header("可用数据集", "平台自动识别项目目录和工作目录中的已处理数据集。")
if rows:
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
else:
    st.warning("未发现已处理数据集。")

section_header("质量检查", "训练前抽查配对切片，确认 CBCT 与 CT 方向和内容一致。")
if datasets:
    dataset_options = {f"{item['name']} ({item['source']})": item for item in datasets}
    selected_label = st.selectbox("数据集", list(dataset_options.keys()))
    selected = dataset_options[selected_label]
    col_a, col_b = st.columns([1, 2])
    with col_a:
        sample_index = st.number_input("样本序号", min_value=0, value=0, step=1)
        if st.button("生成质检预览", type="primary"):
            with st.spinner("正在生成 CBCT/CT 质检预览..."):
                preview_path, info = make_qc_preview(selected, int(sample_index))
                st.session_state["dataset_preview_path"] = str(preview_path)
                st.session_state["dataset_preview_info"] = info
    with col_b:
        preview_path = st.session_state.get("dataset_preview_path")
        if preview_path and Path(preview_path).exists():
            st.image(preview_path, caption=display_path(preview_path), width="stretch")
            st.json(st.session_state.get("dataset_preview_info", {}))
        else:
            callout("点击生成质检预览后，可查看配对 A/B 切片。")

    with st.expander("高级信息：数据集元数据", expanded=False):
        st.json(selected.get("metadata", {}))

section_header("预处理 synthRAD Task2", "从原始病例目录创建隔离的平台数据集。")
with st.form("preprocess_form"):
    col1, col2, col3 = st.columns(3)
    input_dir = col1.text_input("输入病例目录", value=r"E:\Data\synthRAD2025_Task2_Train\Task2\TH")
    dataset_name = col2.text_input("输出数据集名称", value="thorax-512-platform")
    size = col3.number_input("图像尺寸", min_value=128, max_value=1024, value=512, step=64)

    col4, col5, col6 = st.columns(3)
    train_ratio = col4.number_input("训练集比例", min_value=0.1, max_value=0.95, value=0.8, step=0.05)
    slice_step = col5.number_input("切片步长", min_value=1, max_value=20, value=3, step=1)
    min_mask_pixels = col6.number_input("最小掩膜像素", min_value=1, max_value=10000, value=128, step=32)

    col7, col8, col9 = st.columns(3)
    clip_min = col7.number_input("HU 下限", value=-1024)
    clip_max = col8.number_input("HU 上限", value=2000)
    seed = col9.number_input("随机种子", min_value=1, value=2025, step=1)
    overwrite = st.checkbox("覆盖已有输出数据集", value=False)

    config = {
        "conda_env": "MIR",
        "input_dir": input_dir,
        "dataset_name": slugify(dataset_name, "dataset"),
        "size": int(size),
        "train_ratio": float(train_ratio),
        "seed": int(seed),
        "slice_step": int(slice_step),
        "min_mask_pixels": int(min_mask_pixels),
        "clip_min": float(clip_min),
        "clip_max": float(clip_max),
        "overwrite": overwrite,
    }
    command = build_prepare_command(config)
    with st.expander("高级信息：预处理命令", expanded=False):
        st.code(quote_command(command), language="powershell")
    submitted = st.form_submit_button("开始预处理", type="primary")

if submitted:
    try:
        job_id = make_id("preprocess")
        run_dir = WORKSPACE_RUNS / job_id
        job = jobs.start_job(
            "preprocess",
            f"Prepare {config['dataset_name']}",
            command,
            run_dir,
            "preprocess.log",
            metadata={"dataset_name": config["dataset_name"]},
            job_id=job_id,
        )
        st.success(f"预处理任务已启动：{job['id']}")
    except Exception as exc:
        st.error(str(exc))
