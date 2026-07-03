from pathlib import Path

import pandas as pd
import streamlit as st

from training_platform.core import jobs
from training_platform.core.datasets import scan_datasets
from training_platform.core.paths import WORKSPACE_ROOT, display_path, ensure_workspace
from training_platform.core.store import load_state
from training_platform.core.ui import callout, configure_page, detail_grid, metric_cards, page_header, render_shell, run_row, section_header


configure_page("Home")
render_shell("Home")
ensure_workspace()
jobs.refresh_jobs()
datasets = scan_datasets(update_registry=True)
state = load_state()

page_header(
    "CBCT-to-CT 训练工作台",
    "面向本地 MIR 环境的数据准备、模型训练、运行监控、影像对比和模型导出的统一入口。",
)

train_active = jobs.active_jobs("train")
preprocess_active = jobs.active_jobs("preprocess")

total_train_pairs = sum(min(item["counts"].get("train/A", 0), item["counts"].get("train/B", 0)) for item in datasets)
total_test_pairs = sum(min(item["counts"].get("test/A", 0), item["counts"].get("test/B", 0)) for item in datasets)
metric_cards([
    {"label": "数据集", "value": len(datasets), "help": "已登记数据", "accent": "#2563eb"},
    {"label": "训练配对", "value": f"{total_train_pairs:,}", "help": "CBCT/CT 切片", "accent": "#0f9f95"},
    {"label": "实验", "value": len(state["experiments"]), "help": "平台追踪运行", "accent": "#7c3aed"},
    {"label": "任务", "value": len(train_active) + len(preprocess_active), "help": "当前运行中", "accent": "#b54708"},
])

section_header("系统概览", "平台运行文件与原训练代码隔离，便于演示、复现和清理。")
detail_grid([
    ("运行环境", "MIR"),
    ("工作目录", display_path(WORKSPACE_ROOT)),
    ("训练入口", "train.py"),
    ("导出入口", "utils/convert_onnx.py"),
])

section_header("最近任务", "查看平台管理的预处理、训练和导出任务。")
job_rows = []
for job in sorted(state["jobs"].values(), key=lambda item: item.get("created_at", ""), reverse=True)[:8]:
    job_rows.append({
        "id": job["id"],
        "kind": job.get("kind"),
        "status": job.get("status"),
        "pid": job.get("pid"),
        "created": job.get("created_at"),
        "title": job.get("title"),
    })

if job_rows:
    st.dataframe(pd.DataFrame(job_rows), width="stretch", hide_index=True)
else:
    callout("暂无任务。可从数据管理或训练配置页面开始。")

with st.expander("高级信息：启动命令", expanded=False):
    st.code("powershell -ExecutionPolicy Bypass -File training_platform/start_platform.ps1", language="powershell")

if not Path("training_platform/requirements.txt").exists():
    st.warning("requirements.txt is missing.")

with st.expander("当前活动任务详情", expanded=False):
    for job in train_active + preprocess_active:
        run_row(job["title"], f"PID {job.get('pid')} | {job.get('created_at')}", status=job.get("status"))
