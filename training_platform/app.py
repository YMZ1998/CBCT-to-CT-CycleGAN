import streamlit as st

from training_platform.core import jobs
from training_platform.core.datasets import scan_datasets
from training_platform.core.paths import PROJECT_ROOT, WORKSPACE_ROOT, display_path, ensure_workspace
from training_platform.core.store import load_state
from training_platform.core.ui import callout, configure_page, detail_grid, metric_cards, page_header, render_shell, run_row, section_header


configure_page("Home")
render_shell("Home")
ensure_workspace()
jobs.refresh_jobs()
datasets = scan_datasets(update_registry=True)
state = load_state()

page_header(
    "CBCT-to-CT 训练工作台"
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

section_header("运行状态")
detail_grid([
    ("运行环境", "MIR"),
    ("数据状态", f"{len(datasets)} 组"),
    ("实验数量", len(state["experiments"])),
    ("活动任务", len(train_active) + len(preprocess_active)),
])

with st.expander("系统诊断"):
    detail_grid([
        ("工作区", display_path(WORKSPACE_ROOT)),
        ("训练程序", "train.py"),
        ("导出程序", "utils/convert_onnx.py"),
    ])

section_header("最近任务")
recent_jobs = sorted(state["jobs"].values(), key=lambda item: item.get("created_at", ""), reverse=True)[:6]
kind_labels = {
    "train": "训练任务",
    "preprocess": "数据处理",
    "onnx": "模型导出",
}
task_titles = {
    "train": "模型训练",
    "preprocess": "数据准备",
    "onnx": "模型导出",
}

if recent_jobs:
    for job in recent_jobs:
        kind = kind_labels.get(job.get("kind"), "平台任务")
        created = job.get("created_at") or "-"
        title = task_titles.get(job.get("kind"), "平台任务")
        run_row(title, f"任务类型 {kind} · 创建时间 {created}", status=job.get("status"))
else:
    callout("暂无任务。可从数据管理或训练配置页面开始。")

if not (PROJECT_ROOT / "training_platform" / "requirements.txt").exists():
    st.warning("requirements.txt is missing.")
