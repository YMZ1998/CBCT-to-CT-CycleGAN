import shlex
import sys
from pathlib import Path

from .paths import PROJECT_ROOT, WORKSPACE_DATASETS, WORKSPACE_RUNS


def find_env_python(conda_env):
    current = Path(sys.executable)
    if current.name.lower() == "python.exe" and current.parent.parent.name == conda_env:
        return current

    candidates = [
        Path.home() / ".conda" / "envs" / conda_env / "python.exe",
        Path("C:/ProgramData/anaconda3/envs") / conda_env / "python.exe",
        Path("C:/ProgramData/miniconda3/envs") / conda_env / "python.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def conda_python_command(conda_env, script, *args):
    env_python = find_env_python(conda_env)
    if env_python:
        return [str(env_python), "-u", str(script), *map(str, args)]
    return ["conda", "run", "-n", conda_env, "python", "-u", str(script), *map(str, args)]


def quote_command(command):
    return " ".join(shlex.quote(str(part)) for part in command)


def build_train_command(config, dataset):
    command = conda_python_command(
        config["conda_env"],
        PROJECT_ROOT / "train.py",
        "--anatomy", config["anatomy"],
        "--dataset_path", dataset["root_path"],
        "--dataset_name", dataset["dataset_name"],
        "--model_path", WORKSPACE_RUNS,
        "--experiment_name", config["run_id"],
        "--batch_size", config["batch_size"],
        "--n_epochs", config["n_epochs"],
        "--decay_epoch", config["decay_epoch"],
        "--size", config["size"],
        "--generator", config["generator"],
        "--ngf", config["ngf"],
        "--n_cpu", config["n_cpu"],
        "--max_batches", config["max_batches"],
    )

    if config.get("resume"):
        command.append("--resume")
    if not config.get("amp", True):
        command.append("--no-amp")
    if config.get("no_log"):
        command.append("--no-log")
    return command


def build_prepare_command(config):
    command = conda_python_command(
        config["conda_env"],
        PROJECT_ROOT / "prepare_synthrad_task2.py",
        "--input_dir", config["input_dir"],
        "--output_root", WORKSPACE_DATASETS,
        "--dataset_name", config["dataset_name"],
        "--size", config["size"],
        "--train_ratio", config["train_ratio"],
        "--seed", config["seed"],
        "--slice_step", config["slice_step"],
        "--min_mask_pixels", config["min_mask_pixels"],
        "--clip_min", config["clip_min"],
        "--clip_max", config["clip_max"],
    )
    if config.get("overwrite"):
        command.append("--overwrite")
    return command


def build_onnx_command(config):
    output_path = Path(config["run_dir"]) / "export" / f"{config['anatomy']}.onnx"
    command = conda_python_command(
        config["conda_env"],
        PROJECT_ROOT / "utils" / "convert_onnx.py",
        "--anatomy", config["anatomy"],
        "--size", config["size"],
        "--generator", config["generator"],
        "--ngf", config["ngf"],
        "--model_path", WORKSPACE_RUNS,
        "--experiment_name", config["run_id"],
        "--output_path", output_path,
        "--device", config.get("device", "cpu"),
    )
    return command, output_path
