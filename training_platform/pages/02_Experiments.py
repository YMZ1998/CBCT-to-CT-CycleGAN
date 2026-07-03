from pathlib import Path

import streamlit as st

from training_platform.core import jobs
from training_platform.core.commands import build_train_command
from training_platform.core.datasets import scan_datasets
from training_platform.core.paths import WORKSPACE_RUNS, ensure_workspace
from training_platform.core.schemas import experiment_record, make_id, slugify
from training_platform.core.store import load_state, upsert_experiment
from training_platform.core.ui import callout, configure_page, metric_cards, page_header, render_shell, run_row, section_header


configure_page("Experiments")
render_shell("Experiments")
ensure_workspace()
jobs.refresh_jobs()
datasets = scan_datasets(update_registry=True)
state = load_state()

page_header(
    "训练配置"
)

if not datasets:
    st.warning("暂无可用数据集，请先在数据管理页面登记或预处理数据。")
    st.stop()

dataset_options = {item["name"]: item for item in datasets}
existing_runs = sorted(state["experiments"].keys(), reverse=True)


def experiment_dataset_name(dataset_id):
    for item in datasets:
        if item["id"] == dataset_id:
            return item["name"]
    return "未绑定数据"

metric_cards([
    {"label": "数据集", "value": len(datasets), "help": "可选训练输入", "accent": "#2563eb"},
    {"label": "实验", "value": len(existing_runs), "help": "可恢复/导出", "accent": "#7c3aed"},
    {"label": "默认 batch", "value": 8, "help": "MIR 推荐配置", "accent": "#0f9f95"},
    {"label": "运行方式", "value": "隔离", "help": "子进程执行", "accent": "#b54708"},
])

section_header("训练任务")
mode = st.radio("运行模式", ["新建训练", "恢复训练"], horizontal=True)

with st.form("experiment_form"):
    if mode == "恢复训练" and existing_runs:
        selected_run = st.selectbox("恢复实验", existing_runs)
        base_exp = state["experiments"][selected_run]
        base_config = base_exp["config"]
        run_id = selected_run
        default_dataset_id = base_config.get("dataset_id")
    else:
        default_run = make_id("thorax-resunet")
        run_id = st.text_input("实验 ID", value=default_run)
        base_config = {}
        default_dataset_id = None

    labels = list(dataset_options.keys())
    default_index = 0
    if default_dataset_id:
        for idx, item in enumerate(dataset_options.values()):
            if item["id"] == default_dataset_id:
                default_index = idx
                break

    selected_dataset_label = st.selectbox("数据集", labels, index=default_index)
    dataset = dataset_options[selected_dataset_label]

    col1, col2, col3, col4 = st.columns(4)
    anatomy_options = ["thorax", "pelvis", "brain"]
    default_anatomy = base_config.get("anatomy", dataset["anatomy"])
    if default_anatomy not in anatomy_options:
        default_anatomy = "thorax"
    anatomy = col1.selectbox(
        "部位",
        anatomy_options,
        index=anatomy_options.index(default_anatomy),
    )
    size = col2.number_input("尺寸", min_value=128, max_value=1024, value=int(base_config.get("size", dataset["size"])), step=64)
    batch_size = col3.number_input("Batch size", min_value=1, max_value=64, value=int(base_config.get("batch_size", 8)), step=1)
    n_epochs = col4.number_input("训练轮数", min_value=1, max_value=1000, value=int(base_config.get("n_epochs", 100)), step=1)

    with st.expander("高级参数"):
        col5, col6, col7 = st.columns(3)
        decay_epoch = col5.number_input("衰减轮数", min_value=0, max_value=1000, value=int(base_config.get("decay_epoch", 50)), step=1)
        generator = col6.selectbox("生成器", ["resunet", "unet"], index=0 if base_config.get("generator", "resunet") == "resunet" else 1)
        ngf = col7.number_input("NGF", min_value=8, max_value=128, value=int(base_config.get("ngf", 16)), step=8)

        col8, col9, col10 = st.columns(3)
        n_cpu = col8.number_input("CPU 线程", min_value=0, max_value=16, value=int(base_config.get("n_cpu", 4)), step=1)
        max_batches = col9.number_input("最大 batch", min_value=0, max_value=100000, value=int(base_config.get("max_batches", 0)), step=1)
        amp = col10.checkbox("AMP", value=bool(base_config.get("amp", True)))
        no_log = st.checkbox("关闭 Visdom", value=bool(base_config.get("no_log", False)))

    resume = mode == "恢复训练"
    run_id = slugify(run_id, "run")
    config = {
        "conda_env": "MIR",
        "run_id": run_id,
        "dataset_id": dataset["id"],
        "anatomy": anatomy,
        "size": int(size),
        "batch_size": int(batch_size),
        "n_epochs": int(n_epochs),
        "decay_epoch": int(decay_epoch),
        "generator": generator,
        "ngf": int(ngf),
        "n_cpu": int(n_cpu),
        "max_batches": int(max_batches),
        "amp": amp,
        "no_log": no_log,
        "resume": resume,
    }
    command = build_train_command(config, dataset)
    submitted = st.form_submit_button("开始训练", type="primary")

if submitted:
    try:
        run_dir = WORKSPACE_RUNS / run_id
        experiment = experiment_record(run_id, config, command, run_dir)
        upsert_experiment(experiment)
        job = jobs.start_job(
            "train",
            f"Train {run_id}",
            command,
            run_dir,
            "train.log",
            metadata={"run_id": run_id, "dataset_id": dataset["id"]},
            job_id=f"train-{run_id}",
        )
        st.success(f"训练任务已启动：{job['id']}")
    except Exception as exc:
        st.error(str(exc))

section_header("已有实验")
if existing_runs:
    diagnostic_rows = []
    for run in existing_runs[:10]:
        exp = state["experiments"][run]
        run_dir = Path(exp["run_dir"])
        latest = run_dir / "latest.pth"
        ready = latest.exists()
        status = "completed" if ready else "starting"
        experiment_summary = "模型已生成" if ready else "等待产物"
        config_summary = exp.get("config", {})
        dataset_label = experiment_dataset_name(config_summary.get("dataset_id"))
        run_row(run, f"{experiment_summary} · 数据集 {dataset_label}", status=status)
        diagnostic_rows.append({
            "experiment": run,
            "ready": ready,
            "run_dir": str(run_dir),
            "latest": str(latest),
        })
    with st.expander("实验诊断"):
        st.dataframe(diagnostic_rows, width="stretch", hide_index=True)
else:
    callout("暂无已登记实验。")
