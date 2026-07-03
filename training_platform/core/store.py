import json
import os
from copy import deepcopy
from pathlib import Path

from .paths import STATE_PATH, ensure_workspace
from .schemas import default_state, now_iso


def _merge_defaults(state):
    merged = default_state()
    for key, value in state.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def load_state():
    ensure_workspace()
    if not STATE_PATH.exists():
        state = default_state()
        save_state(state)
        return state

    try:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        backup = STATE_PATH.with_suffix(".corrupt.json")
        STATE_PATH.replace(backup)
        state = default_state()
        save_state(state)
        return state

    return _merge_defaults(state)


def save_state(state):
    ensure_workspace()
    tmp_path = STATE_PATH.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, STATE_PATH)


def update_state(mutator):
    state = load_state()
    next_state = deepcopy(state)
    result = mutator(next_state)
    save_state(next_state)
    return result if result is not None else next_state


def upsert_dataset(record):
    def mutate(state):
        state["datasets"][record["id"]] = record

    update_state(mutate)


def upsert_experiment(record):
    def mutate(state):
        record["updated_at"] = now_iso()
        state["experiments"][record["id"]] = record

    update_state(mutate)


def upsert_job(record):
    def mutate(state):
        state["jobs"][record["id"]] = record

    update_state(mutate)


def patch_job(job_id, **updates):
    def mutate(state):
        job = state["jobs"].setdefault(job_id, {})
        job.update(updates)
        job["updated_at"] = now_iso()
        return job

    return update_state(mutate)


def get_job(job_id):
    return load_state()["jobs"].get(job_id)


def read_json_file(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default

