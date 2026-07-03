from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLATFORM_ROOT = PROJECT_ROOT / "training_platform"
WORKSPACE_ROOT = PLATFORM_ROOT / "workspace"
WORKSPACE_DATASETS = WORKSPACE_ROOT / "datasets"
WORKSPACE_RUNS = WORKSPACE_ROOT / "runs"
WORKSPACE_QC = WORKSPACE_ROOT / "qc"
STATE_PATH = WORKSPACE_ROOT / "state.json"


def ensure_workspace():
    for path in (WORKSPACE_ROOT, WORKSPACE_DATASETS, WORKSPACE_RUNS, WORKSPACE_QC):
        path.mkdir(parents=True, exist_ok=True)


def resolve_project_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def as_posix(path):
    return str(Path(path).resolve()).replace("\\", "/")


def display_path(path):
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(Path(path).resolve())

