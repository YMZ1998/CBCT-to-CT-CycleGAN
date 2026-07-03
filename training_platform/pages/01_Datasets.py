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
    "Datasets",
    "Register processed CycleGAN datasets, inspect CBCT/CT pairing, and launch synthRAD Task2 preprocessing.",
)

if st.button("Refresh dataset registry", width="content"):
    st.toast("Dataset registry refreshed")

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
    {"label": "Datasets", "value": len(datasets), "help": "project + platform", "accent": "#2563eb"},
    {"label": "Train pairs", "value": f"{total_train_pairs:,}", "help": "available for training", "accent": "#0f9f95"},
    {"label": "Test pairs", "value": f"{total_test_pairs:,}", "help": "available for validation", "accent": "#7c3aed"},
    {"label": "Target format", "value": "NPY", "help": "CycleGAN train/A train/B", "accent": "#b54708"},
])

section_header("Available Datasets", "Processed datasets detected in the project and platform workspaces.")
if rows:
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
else:
    st.warning("No processed datasets found.")

section_header("Quality Check", "Inspect paired A/B axial slices before launching training.")
if datasets:
    dataset_options = {f"{item['name']} ({item['source']})": item for item in datasets}
    selected_label = st.selectbox("Dataset", list(dataset_options.keys()))
    selected = dataset_options[selected_label]
    col_a, col_b = st.columns([1, 2])
    with col_a:
        sample_index = st.number_input("Sample index", min_value=0, value=0, step=1)
        if st.button("Generate QC preview", type="primary"):
            with st.spinner("Rendering CBCT/CT pair preview..."):
                preview_path, info = make_qc_preview(selected, int(sample_index))
                st.session_state["dataset_preview_path"] = str(preview_path)
                st.session_state["dataset_preview_info"] = info
    with col_b:
        preview_path = st.session_state.get("dataset_preview_path")
        if preview_path and Path(preview_path).exists():
            st.image(preview_path, caption=display_path(preview_path), width="stretch")
            st.json(st.session_state.get("dataset_preview_info", {}))
        else:
            callout("Generate a QC preview to inspect paired A/B slices.")

    with st.expander("Dataset metadata", expanded=False):
        st.json(selected.get("metadata", {}))

section_header("Preprocess synthRAD Task2", "Create an isolated platform dataset from raw case folders.")
with st.form("preprocess_form"):
    col1, col2, col3 = st.columns(3)
    input_dir = col1.text_input("Input case directory", value=r"E:\Data\synthRAD2025_Task2_Train\Task2\TH")
    dataset_name = col2.text_input("Output dataset name", value="thorax-512-platform")
    size = col3.number_input("Image size", min_value=128, max_value=1024, value=512, step=64)

    col4, col5, col6 = st.columns(3)
    train_ratio = col4.number_input("Train ratio", min_value=0.1, max_value=0.95, value=0.8, step=0.05)
    slice_step = col5.number_input("Slice step", min_value=1, max_value=20, value=3, step=1)
    min_mask_pixels = col6.number_input("Min mask pixels", min_value=1, max_value=10000, value=128, step=32)

    col7, col8, col9 = st.columns(3)
    clip_min = col7.number_input("Clip min HU", value=-1024)
    clip_max = col8.number_input("Clip max HU", value=2000)
    seed = col9.number_input("Seed", min_value=1, value=2025, step=1)
    overwrite = st.checkbox("Overwrite existing output dataset", value=False)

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
    st.code(quote_command(command), language="powershell")
    submitted = st.form_submit_button("Start preprocessing", type="primary")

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
        st.success(f"Preprocess job started: {job['id']}")
    except Exception as exc:
        st.error(str(exc))
