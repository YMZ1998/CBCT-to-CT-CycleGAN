import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

from .log_parser import write_metrics_jsonl
from .paths import PROJECT_ROOT
from .schemas import ACTIVE_STATES, FINAL_STATES, job_record, make_id, now_iso
from .store import load_state, patch_job, upsert_job


def is_pid_running(pid):
    if not pid:
        return False
    try:
        process = psutil.Process(int(pid))
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return False


def active_jobs(kind=None):
    refresh_jobs()
    jobs = load_state()["jobs"].values()
    return [
        job for job in jobs
        if job.get("status") in ACTIVE_STATES and (kind is None or job.get("kind") == kind)
    ]


def can_start_kind(kind):
    if kind in {"train", "preprocess"}:
        return len(active_jobs(kind)) == 0
    return True


def _read_status_file(job):
    status_path = Path(job["run_dir"]) / f"{job['id']}.status.json"
    if not status_path.exists():
        return None
    try:
        return json.loads(status_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def refresh_jobs():
    state = load_state()
    for job in list(state["jobs"].values()):
        status = job.get("status")
        if status in FINAL_STATES:
            continue

        status_payload = _read_status_file(job)
        if status_payload and status_payload.get("status") in FINAL_STATES:
            patch_job(
                job["id"],
                status=status_payload.get("status"),
                returncode=status_payload.get("returncode"),
                finished_at=status_payload.get("finished_at", now_iso()),
            )
            continue

        pid = job.get("pid")
        if status in ACTIVE_STATES and pid and not is_pid_running(pid):
            new_status = "stopped" if status == "stopping" else "completed"
            patch_job(job["id"], status=new_status, finished_at=now_iso())

        if job.get("kind") == "train" and job.get("log_path"):
            run_dir = Path(job["run_dir"])
            try:
                latest, _ = write_metrics_jsonl(job["log_path"], run_dir / "metrics.jsonl")
                if latest:
                    patch_job(job["id"], latest_metrics=latest)
            except OSError:
                pass


def start_job(kind, title, command, run_dir, log_name, metadata=None, job_id=None):
    if not can_start_kind(kind):
        raise RuntimeError(f"An active {kind} job is already running.")

    job_id = job_id or make_id(kind)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / log_name
    status_path = run_dir / f"{job_id}.status.json"

    record = job_record(job_id, kind, title, command, run_dir, log_path, metadata=metadata)
    upsert_job(record)

    runner_command = [
        sys.executable,
        "-m",
        "training_platform.core.runner",
        "--job-id", job_id,
        "--kind", kind,
        "--run-dir", str(run_dir),
        "--log-path", str(log_path),
        "--status-path", str(status_path),
        "--command-json", json.dumps(command),
    ]

    runner_log = run_dir / f"{job_id}.runner.log"
    with runner_log.open("a", encoding="utf-8", errors="replace") as handle:
        process = subprocess.Popen(
            runner_command,
            cwd=str(PROJECT_ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )

    patch_job(job_id, pid=process.pid, status="starting", runner_command=runner_command)
    return load_state()["jobs"][job_id]


def stop_job(job_id, timeout=8):
    job = load_state()["jobs"].get(job_id)
    if not job:
        raise KeyError(f"Unknown job: {job_id}")

    patch_job(job_id, status="stopping", stop_requested_at=now_iso())
    pids = [job.get("child_pid"), job.get("pid")]

    for pid in pids:
        if not pid:
            continue
        try:
            process = psutil.Process(int(pid))
        except (psutil.NoSuchProcess, ValueError):
            continue

        children = process.children(recursive=True)
        for child in children:
            try:
                child.terminate()
            except psutil.Error:
                pass
        try:
            process.terminate()
        except psutil.Error:
            pass

        gone, alive = psutil.wait_procs(children + [process], timeout=timeout)
        for proc in alive:
            try:
                proc.kill()
            except psutil.Error:
                pass

    patch_job(job_id, status="stopped", finished_at=now_iso())


def tail_log(path, max_chars=20000):
    path = Path(path)
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - max_chars), os.SEEK_SET)
        return handle.read().decode("utf-8", errors="replace")


def gpu_snapshot():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    if result.returncode != 0:
        return []

    rows = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 4:
            rows.append({
                "name": parts[0],
                "memory_used_mb": parts[1],
                "memory_total_mb": parts[2],
                "utilization_percent": parts[3],
            })
    return rows

