import re
from datetime import datetime


FINAL_STATES = {"completed", "failed", "stopped"}
ACTIVE_STATES = {"starting", "running", "stopping"}


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def slugify(value, fallback="item"):
    value = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value).strip())
    value = value.strip("-._")
    return value or fallback


def make_id(prefix):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{stamp}"


def default_state():
    return {
        "version": 1,
        "settings": {
            "conda_env": "MIR",
            "single_train_job": True,
            "single_preprocess_job": True,
        },
        "datasets": {},
        "experiments": {},
        "jobs": {},
    }


def dataset_record(dataset_id, name, path, root_path, dataset_name, source, anatomy, size, counts, metadata=None):
    return {
        "id": dataset_id,
        "name": name,
        "path": str(path),
        "root_path": str(root_path),
        "dataset_name": dataset_name,
        "source": source,
        "anatomy": anatomy,
        "size": size,
        "counts": counts,
        "metadata": metadata or {},
        "updated_at": now_iso(),
    }


def experiment_record(run_id, config, command, run_dir):
    created_at = now_iso()
    return {
        "id": run_id,
        "run_id": run_id,
        "config": config,
        "command": command,
        "run_dir": str(run_dir),
        "created_at": created_at,
        "updated_at": created_at,
    }


def job_record(job_id, kind, title, command, run_dir, log_path, status="starting", metadata=None):
    created_at = now_iso()
    return {
        "id": job_id,
        "kind": kind,
        "title": title,
        "command": command,
        "run_dir": str(run_dir),
        "log_path": str(log_path),
        "status": status,
        "pid": None,
        "child_pid": None,
        "returncode": None,
        "metadata": metadata or {},
        "created_at": created_at,
        "updated_at": created_at,
        "finished_at": None,
    }

