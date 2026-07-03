from pathlib import Path

import pandas as pd
import streamlit as st

from training_platform.core import jobs
from training_platform.core.commands import quote_command
from training_platform.core.datasets import scan_datasets
from training_platform.core.onnx_export import build_export_job
from training_platform.core.preview import generate_run_preview
from training_platform.core.store import load_state
from training_platform.core.ui import callout, configure_page, metric_cards, page_header, render_shell, section_header


configure_page("Artifacts")
render_shell("Artifacts")
jobs.refresh_jobs()
datasets = scan_datasets(update_registry=True)
state = load_state()

page_header(
    "Artifacts",
    "Inspect checkpoints, generate model previews, and export ONNX models per run.",
)

experiments = state["experiments"]
if not experiments:
    callout("No experiments are registered yet.")
    st.stop()

run_id = st.selectbox("Run", sorted(experiments.keys(), reverse=True))
experiment = experiments[run_id]
run_dir = Path(experiment["run_dir"])

section_header("Checkpoints", "Training snapshots produced by the selected run.")
checkpoint_names = ["latest.pth", "netG_A2B.pth", "netG_B2A.pth", "netD_A.pth", "netD_B.pth"]
rows = []
for name in checkpoint_names:
    path = run_dir / name
    rows.append({
        "file": name,
        "exists": path.exists(),
        "size_mb": round(path.stat().st_size / 1024 / 1024, 2) if path.exists() else None,
        "path": str(path),
    })
metric_cards([
    {"label": "Run", "value": run_id[:18], "help": "selected experiment", "accent": "#2563eb"},
    {"label": "Checkpoints", "value": sum(1 for row in rows if row["exists"]), "help": "files available", "accent": "#0f9f95"},
    {"label": "Preview images", "value": len(list((run_dir / "preview").glob("*.png"))) if (run_dir / "preview").exists() else 0, "help": "generated samples", "accent": "#7c3aed"},
    {"label": "ONNX files", "value": len(list((run_dir / "export").glob("*.onnx"))) if (run_dir / "export").exists() else 0, "help": "export artifacts", "accent": "#b54708"},
])
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

dataset_id = experiment["config"].get("dataset_id")
dataset = next((item for item in datasets if item["id"] == dataset_id), None)

section_header("Preview", "Render real_A, fake_B, and real_B comparison images from the generator.")
if dataset is None:
    st.warning("Dataset record for this run was not found. Refresh Datasets first.")
else:
    col1, col2, col3 = st.columns(3)
    count = col1.number_input("Preview count", min_value=1, max_value=8, value=3, step=1)
    device = col2.selectbox("Device", ["auto", "cpu", "cuda"], index=0)
    if col3.button("Generate preview", type="primary", width="stretch"):
        try:
            with st.spinner("Running generator preview..."):
                saved = generate_run_preview(experiment, dataset, count=int(count), device=device)
            st.success(f"Generated {len(saved)} preview images.")
        except Exception as exc:
            st.error(str(exc))

preview_dir = run_dir / "preview"
if preview_dir.exists():
    previews = sorted(preview_dir.glob("*.png"))
    if previews:
        st.image([str(path) for path in previews], caption=[path.name for path in previews], width="stretch")
    else:
        callout("No preview images yet.")

section_header("ONNX Export", "Export netG_A2B.pth into an installer-ready ONNX model.")
export_device = st.selectbox("Export device", ["cpu", "auto", "cuda"], index=0)
command, output_path = build_export_job(experiment, conda_env="MIR", device=export_device)
st.code(quote_command(command), language="powershell")
if st.button("Start ONNX export", type="primary"):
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
        st.success(f"ONNX export job started: {job['id']}")
    except Exception as exc:
        st.error(str(exc))

export_dir = run_dir / "export"
if export_dir.exists():
    onnx_files = sorted(export_dir.glob("*.onnx"))
    if onnx_files:
        st.markdown("### Exported ONNX")
        st.dataframe(pd.DataFrame([{
            "file": path.name,
            "size_mb": round(path.stat().st_size / 1024 / 1024, 2),
            "path": str(path),
        } for path in onnx_files]), width="stretch", hide_index=True)
