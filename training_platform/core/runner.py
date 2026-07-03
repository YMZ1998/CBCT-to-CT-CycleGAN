import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .paths import PROJECT_ROOT
from .schemas import now_iso
from .store import patch_job


def write_status(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def main():
    parser = argparse.ArgumentParser(description="Run a platform job and persist status.")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--kind", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--log-path", required=True)
    parser.add_argument("--status-path", required=True)
    parser.add_argument("--command-json", required=True)
    args = parser.parse_args()

    command = json.loads(args.command_json)
    run_dir = Path(args.run_dir)
    log_path = Path(args.log_path)
    status_path = Path(args.status_path)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    child = None
    patch_job(args.job_id, status="running", pid=os.getpid(), started_at=now_iso())
    write_status(status_path, {
        "job_id": args.job_id,
        "kind": args.kind,
        "status": "running",
        "pid": os.getpid(),
        "command": command,
        "started_at": now_iso(),
    })

    try:
        with log_path.open("a", encoding="utf-8", errors="replace") as log_file:
            log_file.write("\n" + "=" * 80 + "\n")
            log_file.write(f"Job {args.job_id} started at {now_iso()}\n")
            log_file.write("Command: " + " ".join(map(str, command)) + "\n")
            log_file.write("=" * 80 + "\n")
            log_file.flush()

            child = subprocess.Popen(
                command,
                cwd=str(PROJECT_ROOT),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
            patch_job(args.job_id, child_pid=child.pid)
            returncode = child.wait()

            status = "completed" if returncode == 0 else "failed"
            log_file.write("\n" + "=" * 80 + "\n")
            log_file.write(f"Job {args.job_id} finished at {now_iso()} with returncode {returncode}\n")
            log_file.write("=" * 80 + "\n")

        patch_job(args.job_id, status=status, returncode=returncode, finished_at=now_iso())
        write_status(status_path, {
            "job_id": args.job_id,
            "kind": args.kind,
            "status": status,
            "pid": os.getpid(),
            "child_pid": child.pid if child else None,
            "returncode": returncode,
            "finished_at": now_iso(),
        })
        return returncode
    except KeyboardInterrupt:
        if child and child.poll() is None:
            child.terminate()
        patch_job(args.job_id, status="stopped", returncode=-2, finished_at=now_iso())
        write_status(status_path, {
            "job_id": args.job_id,
            "kind": args.kind,
            "status": "stopped",
            "returncode": -2,
            "finished_at": now_iso(),
        })
        return 130
    except Exception as exc:
        if child and child.poll() is None:
            child.terminate()
        with log_path.open("a", encoding="utf-8", errors="replace") as log_file:
            log_file.write(f"\nRunner failed: {exc}\n")
        patch_job(args.job_id, status="failed", returncode=-1, error=str(exc), finished_at=now_iso())
        write_status(status_path, {
            "job_id": args.job_id,
            "kind": args.kind,
            "status": "failed",
            "returncode": -1,
            "error": str(exc),
            "finished_at": now_iso(),
        })
        return 1


if __name__ == "__main__":
    sys.exit(main())

