from pathlib import Path

import pandas as pd
import streamlit as st

from training_platform.core import jobs
from training_platform.core.datasets import scan_datasets
from training_platform.core.paths import WORKSPACE_ROOT, display_path, ensure_workspace
from training_platform.core.store import load_state
from training_platform.core.ui import callout, configure_page, metric_cards, page_header, render_shell, run_row, section_header


configure_page("Home")
render_shell("Home")
ensure_workspace()
jobs.refresh_jobs()
datasets = scan_datasets(update_registry=True)
state = load_state()

page_header(
    "CBCT-to-CT Training Platform",
    "Local Streamlit control center for synthRAD dataset preparation, CycleGAN training, monitoring, and ONNX export.",
)

train_active = jobs.active_jobs("train")
preprocess_active = jobs.active_jobs("preprocess")

total_train_pairs = sum(min(item["counts"].get("train/A", 0), item["counts"].get("train/B", 0)) for item in datasets)
total_test_pairs = sum(min(item["counts"].get("test/A", 0), item["counts"].get("test/B", 0)) for item in datasets)
metric_cards([
    {"label": "Datasets", "value": len(datasets), "help": "registered processed sets", "accent": "#2563eb"},
    {"label": "Train pairs", "value": f"{total_train_pairs:,}", "help": "paired CBCT/CT slices", "accent": "#0f9f95"},
    {"label": "Experiments", "value": len(state["experiments"]), "help": "tracked platform runs", "accent": "#7c3aed"},
    {"label": "Active jobs", "value": len(train_active) + len(preprocess_active), "help": "training and preprocessing", "accent": "#b54708"},
])

section_header("Workspace", "Runtime files are isolated from the original training code.")
st.markdown(
    f"""
    <div class="platform-panel">
      <div style="font-weight:760;margin-bottom:6px;">Isolated output root</div>
      <div class="platform-subtle">{display_path(WORKSPACE_ROOT)}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

section_header("Recent Jobs", "Latest platform-managed subprocesses and their current status.")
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
    callout("No jobs yet. Start with Datasets or Experiments from the sidebar.")

section_header("Quick Start", "Use the launcher so the app always runs from the project root and MIR environment.")
st.code("powershell -ExecutionPolicy Bypass -File training_platform/start_platform.ps1", language="powershell")

if not Path("training_platform/requirements.txt").exists():
    st.warning("requirements.txt is missing.")

with st.expander("Current active job details", expanded=False):
    for job in train_active + preprocess_active:
        run_row(job["title"], f"PID {job.get('pid')} | {job.get('created_at')}", status=job.get("status"))
