import json
from pathlib import Path

import pandas as pd
import streamlit as st

from training_platform.core import jobs
from training_platform.core.log_parser import parse_training_log
from training_platform.core.store import load_state
from training_platform.core.ui import callout, configure_page, metric_cards, page_header, render_shell, section_header, status_badge


configure_page("Monitor")
render_shell("Monitor")
jobs.refresh_jobs()
state = load_state()

page_header(
    "Monitor",
    "Track subprocess status, training logs, parsed losses, and local GPU usage.",
)

section_header("System Snapshot", "Refresh job state and inspect local GPU availability.")
col1, col2 = st.columns([1, 4])
if col1.button("Refresh", width="stretch"):
    jobs.refresh_jobs()
    st.rerun()

gpu_rows = jobs.gpu_snapshot()
with col2:
    if gpu_rows:
        st.dataframe(pd.DataFrame(gpu_rows), width="stretch", hide_index=True)
    else:
        callout("No nvidia-smi GPU snapshot available.")

job_rows = []
for job in sorted(state["jobs"].values(), key=lambda item: item.get("created_at", ""), reverse=True):
    job_rows.append({
        "id": job["id"],
        "kind": job.get("kind"),
        "status": job.get("status"),
        "pid": job.get("pid"),
        "child_pid": job.get("child_pid"),
        "returncode": job.get("returncode"),
        "created": job.get("created_at"),
        "finished": job.get("finished_at"),
    })

active_count = sum(1 for row in job_rows if row["status"] in {"starting", "running", "stopping"})
metric_cards([
    {"label": "Jobs", "value": len(job_rows), "help": "tracked subprocesses", "accent": "#2563eb"},
    {"label": "Active", "value": active_count, "help": "currently running", "accent": "#0f9f95"},
    {"label": "Completed", "value": sum(1 for row in job_rows if row["status"] == "completed"), "help": "successful jobs", "accent": "#7c3aed"},
    {"label": "Failed/Stopped", "value": sum(1 for row in job_rows if row["status"] in {"failed", "stopped"}), "help": "requires review", "accent": "#c4320a"},
])

section_header("Jobs", "Select a job to inspect its command, metrics, and log tail.")
if job_rows:
    st.dataframe(pd.DataFrame(job_rows), width="stretch", hide_index=True)
else:
    callout("No jobs have been started.")
    st.stop()

selected_job_id = st.selectbox("Inspect job", [row["id"] for row in job_rows])
selected_job = state["jobs"][selected_job_id]

cols = st.columns(4)
cols[0].markdown(f"Status<br>{status_badge(selected_job.get('status'))}", unsafe_allow_html=True)
cols[1].metric("PID", selected_job.get("pid") or "-")
cols[2].metric("Child PID", selected_job.get("child_pid") or "-")
cols[3].metric("Return code", selected_job.get("returncode") if selected_job.get("returncode") is not None else "-")

if selected_job.get("status") in {"starting", "running", "stopping"}:
    if st.button("Stop selected job", type="primary"):
        try:
            jobs.stop_job(selected_job_id)
            st.success("Stop requested.")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

section_header("Command", "The subprocess invocation captured by the platform runner.")
st.code(" ".join(map(str, selected_job.get("command", []))), language="powershell")

log_path = selected_job.get("log_path")
if log_path:
    section_header("Metrics", "Parsed training progress from stdout.")
    latest, metrics = parse_training_log(log_path)
    if latest:
        st.json(latest)
    if metrics:
        df = pd.DataFrame(metrics).drop_duplicates(subset=["epoch"], keep="last")
        st.line_chart(df.set_index("epoch")[["loss"]])
    else:
        callout("No training metrics parsed yet.")

    section_header("Log Tail", "Most recent job output.")
    st.code(jobs.tail_log(log_path), language="text")

    run_dir = Path(selected_job["run_dir"])
    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.exists():
        with st.expander("metrics.jsonl", expanded=False):
            st.code(metrics_path.read_text(encoding="utf-8", errors="replace"), language="json")
