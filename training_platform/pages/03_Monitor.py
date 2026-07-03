import pandas as pd
import streamlit as st

from training_platform.core import jobs
from training_platform.core.log_parser import parse_training_log
from training_platform.core.store import load_state
from training_platform.core.ui import callout, configure_page, detail_grid, metric_cards, page_header, render_shell, run_row, section_header, status_badge


configure_page("Monitor")
render_shell("Monitor")
jobs.refresh_jobs()
state = load_state()

page_header(
    "运行监控"
)

section_header("资源状态")
if st.button("刷新", width="content"):
    jobs.refresh_jobs()
    st.rerun()

gpu_rows = jobs.gpu_snapshot()
gpu_available = len(gpu_rows)
detail_grid([
    ("计算资源", f"{gpu_available} 张 GPU" if gpu_available else "待检测"),
    ("任务队列", len(state["jobs"])),
])
with st.expander("硬件诊断"):
    if gpu_rows:
        st.dataframe(pd.DataFrame(gpu_rows), width="stretch", hide_index=True)
    else:
        callout("未读取到 GPU 信息。")

job_rows = []
for job in sorted(state["jobs"].values(), key=lambda item: item.get("created_at", ""), reverse=True):
    job_rows.append({
        "id": job["id"],
        "kind": job.get("kind"),
        "status": job.get("status"),
        "created": job.get("created_at"),
        "finished": job.get("finished_at"),
    })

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


def task_label(job):
    title = task_titles.get(job.get("kind"), "平台任务")
    created = job.get("created_at") or "-"
    return f"{title} · {created}"

active_count = sum(1 for row in job_rows if row["status"] in {"starting", "running", "stopping"})
metric_cards([
    {"label": "任务", "value": len(job_rows), "help": "平台追踪", "accent": "#2563eb"},
    {"label": "运行中", "value": active_count, "help": "当前活动", "accent": "#0f9f95"},
    {"label": "已完成", "value": sum(1 for row in job_rows if row["status"] == "completed"), "help": "成功结束", "accent": "#7c3aed"},
    {"label": "需关注", "value": sum(1 for row in job_rows if row["status"] in {"failed", "stopped"}), "help": "失败或停止", "accent": "#c4320a"},
])

section_header("任务列表")
if job_rows:
    for row in job_rows:
        kind = kind_labels.get(row.get("kind"), "平台任务")
        created = row.get("created") or "-"
        finished = row.get("finished") or "进行中"
        run_row(
            task_titles.get(row.get("kind"), "平台任务"),
            f"任务类型 {kind} · 创建时间 {created} · 结束时间 {finished}",
            status=row.get("status"),
        )
else:
    callout("暂无已启动任务。")
    st.stop()

selected_job_id = st.selectbox(
    "查看任务",
    [row["id"] for row in job_rows],
    format_func=lambda job_id: task_label(state["jobs"][job_id]),
)
selected_job = state["jobs"][selected_job_id]

cols = st.columns([1, 3])
cols[0].markdown(f"状态<br>{status_badge(selected_job.get('status'))}", unsafe_allow_html=True)
with cols[1]:
    detail_grid([
        ("任务类型", kind_labels.get(selected_job.get("kind"), "平台任务")),
        ("创建时间", selected_job.get("created_at") or "-"),
        ("结束时间", selected_job.get("finished_at") or "进行中"),
    ])

with st.expander("运行诊断"):
    detail_grid([
        ("任务 ID", selected_job.get("id") or selected_job_id),
        ("PID", selected_job.get("pid") or "-"),
        ("Child PID", selected_job.get("child_pid") or "-"),
        ("Return code", selected_job.get("returncode") if selected_job.get("returncode") is not None else "-"),
    ])

if selected_job.get("status") in {"starting", "running", "stopping"}:
    if st.button("停止当前任务", type="primary"):
        try:
            jobs.stop_job(selected_job_id)
            st.success("已发送停止请求。")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

log_path = selected_job.get("log_path")
if log_path:
    section_header("训练指标")
    latest, metrics = parse_training_log(log_path)
    if latest:
        st.json(latest)
    if metrics:
        df = pd.DataFrame(metrics).drop_duplicates(subset=["epoch"], keep="last")
        st.line_chart(df.set_index("epoch")[["loss"]])
    else:
        callout("暂未解析到训练指标。")
