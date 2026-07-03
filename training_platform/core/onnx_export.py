from pathlib import Path

from .commands import build_onnx_command


def export_config_from_experiment(experiment, conda_env="MIR", device="cpu"):
    config = experiment["config"]
    run_dir = Path(experiment["run_dir"])
    return {
        "conda_env": conda_env,
        "run_id": experiment["run_id"],
        "run_dir": str(run_dir),
        "anatomy": config.get("anatomy", "thorax"),
        "size": int(config.get("size", 512)),
        "generator": config.get("generator", "resunet"),
        "ngf": int(config.get("ngf", 16)),
        "device": device,
    }


def build_export_job(experiment, conda_env="MIR", device="cpu"):
    config = export_config_from_experiment(experiment, conda_env=conda_env, device=device)
    return build_onnx_command(config)

