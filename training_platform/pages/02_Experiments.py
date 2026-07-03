from pathlib import Path

import streamlit as st

from training_platform.core import jobs
from training_platform.core.commands import build_train_command, quote_command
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
    "Experiments",
    "Create or resume CycleGAN training runs using the existing train.py entrypoint.",
)

if not datasets:
    st.warning("No dataset is available. Prepare or register a dataset first.")
    st.stop()

dataset_options = {f"{item['name']} ({item['source']})": item for item in datasets}
existing_runs = sorted(state["experiments"].keys(), reverse=True)

metric_cards([
    {"label": "Datasets", "value": len(datasets), "help": "registered inputs", "accent": "#2563eb"},
    {"label": "Tracked runs", "value": len(existing_runs), "help": "available for resume/export", "accent": "#7c3aed"},
    {"label": "Default batch", "value": 8, "help": "MIR profile", "accent": "#0f9f95"},
    {"label": "Runner", "value": "train.py", "help": "subprocess isolated", "accent": "#b54708"},
])

section_header("Run Configuration", "Create a new experiment or resume a previous platform run.")
mode = st.radio("Run mode", ["New run", "Resume existing run"], horizontal=True)

with st.form("experiment_form"):
    if mode == "Resume existing run" and existing_runs:
        selected_run = st.selectbox("Run to resume", existing_runs)
        base_exp = state["experiments"][selected_run]
        base_config = base_exp["config"]
        run_id = selected_run
        default_dataset_id = base_config.get("dataset_id")
    else:
        default_run = make_id("thorax-resunet")
        run_id = st.text_input("Run ID", value=default_run)
        base_config = {}
        default_dataset_id = None

    labels = list(dataset_options.keys())
    default_index = 0
    if default_dataset_id:
        for idx, item in enumerate(dataset_options.values()):
            if item["id"] == default_dataset_id:
                default_index = idx
                break

    selected_dataset_label = st.selectbox("Dataset", labels, index=default_index)
    dataset = dataset_options[selected_dataset_label]

    col1, col2, col3, col4 = st.columns(4)
    anatomy_options = ["thorax", "pelvis", "brain"]
    default_anatomy = base_config.get("anatomy", dataset["anatomy"])
    if default_anatomy not in anatomy_options:
        default_anatomy = "thorax"
    anatomy = col1.selectbox(
        "Anatomy",
        anatomy_options,
        index=anatomy_options.index(default_anatomy),
    )
    size = col2.number_input("Size", min_value=128, max_value=1024, value=int(base_config.get("size", dataset["size"])), step=64)
    batch_size = col3.number_input("Batch size", min_value=1, max_value=64, value=int(base_config.get("batch_size", 8)), step=1)
    n_epochs = col4.number_input("N epochs", min_value=1, max_value=1000, value=int(base_config.get("n_epochs", 100)), step=1)

    col5, col6, col7, col8 = st.columns(4)
    decay_epoch = col5.number_input("Decay epoch", min_value=0, max_value=1000, value=int(base_config.get("decay_epoch", 50)), step=1)
    generator = col6.selectbox("Generator", ["resunet", "unet"], index=0 if base_config.get("generator", "resunet") == "resunet" else 1)
    ngf = col7.number_input("NGF", min_value=8, max_value=128, value=int(base_config.get("ngf", 16)), step=8)
    n_cpu = col8.number_input("CPU workers", min_value=0, max_value=16, value=int(base_config.get("n_cpu", 4)), step=1)

    col9, col10, col11 = st.columns(3)
    max_batches = col9.number_input("Max batches", min_value=0, max_value=100000, value=int(base_config.get("max_batches", 0)), step=1)
    amp = col10.checkbox("AMP", value=bool(base_config.get("amp", True)))
    no_log = col11.checkbox("Disable Visdom logging", value=bool(base_config.get("no_log", False)))

    resume = mode == "Resume existing run"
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
    section_header("Command Preview", "This exact command will be executed in the platform runner.")
    st.code(quote_command(command), language="powershell")
    submitted = st.form_submit_button("Start training", type="primary")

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
        st.success(f"Training job started: {job['id']}")
    except Exception as exc:
        st.error(str(exc))

section_header("Existing Runs", "Recent platform experiments and checkpoint availability.")
if existing_runs:
    for run in existing_runs[:10]:
        exp = state["experiments"][run]
        run_dir = Path(exp["run_dir"])
        latest = run_dir / "latest.pth"
        status = "completed" if latest.exists() else "starting"
        run_row(run, f"{run_dir} | latest checkpoint: {latest.exists()}", status=status)
else:
    callout("No experiments have been registered yet.")
