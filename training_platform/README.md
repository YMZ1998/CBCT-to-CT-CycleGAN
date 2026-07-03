# CBCT-to-CT Training Platform

Local Streamlit platform for dataset preparation, CycleGAN training, monitoring, preview generation, and ONNX export.

## Install

The current MIR environment already contains the project ML stack. Install the UI dependency once:

```powershell
conda run -n MIR python -m pip install -r training_platform/requirements.txt
```

## Start

Recommended Windows launcher:

```powershell
powershell -ExecutionPolicy Bypass -File training_platform/start_platform.ps1
```

Alternative direct command:

```powershell
cd training_platform
conda run -n MIR python -m streamlit run app.py
```

## Design

- All platform code lives in `training_platform/`.
- Runtime state and outputs live in `training_platform/workspace/`.
- Training uses the existing root `train.py` through a subprocess.
- Preprocessing uses the existing root `prepare_synthrad_task2.py` through a subprocess.
- ONNX export uses the existing `utils/convert_onnx.py` through a subprocess.

## Outputs

- `workspace/state.json`: local registry for datasets, experiments, and jobs.
- `workspace/datasets/<dataset_name>/`: datasets created from the platform.
- `workspace/runs/<run_id>/`: logs, checkpoints, previews, metrics, and ONNX exports.
