import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .paths import PROJECT_ROOT, WORKSPACE_DATASETS, WORKSPACE_QC
from .schemas import dataset_record
from .store import upsert_dataset


SPLITS = ("train", "test")
DOMAINS = ("A", "B")


def infer_anatomy_and_size(name):
    parts = name.split("-")
    anatomy = parts[0] if parts else "thorax"
    size = 512
    for part in reversed(parts):
        if part.isdigit():
            size = int(part)
            break
    return anatomy, size


def is_dataset_dir(path):
    path = Path(path)
    return all((path / split / domain).exists() for split in SPLITS for domain in DOMAINS)


def count_dataset_files(path):
    path = Path(path)
    counts = {}
    for split in SPLITS:
        for domain in DOMAINS:
            counts[f"{split}/{domain}"] = len(list((path / split / domain).glob("*.npy")))
    return counts


def load_metadata(path):
    metadata_path = Path(path) / "metadata.json"
    if not metadata_path.exists():
        return {}
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"metadata_error": "metadata.json is not valid JSON"}


def scan_dataset_root(root, source):
    root = Path(root)
    if not root.exists():
        return []

    records = []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or not is_dataset_dir(path):
            continue
        anatomy, size = infer_anatomy_and_size(path.name)
        dataset_id = f"{source}:{path.name}"
        records.append(dataset_record(
            dataset_id=dataset_id,
            name=path.name,
            path=path,
            root_path=path.parent,
            dataset_name=path.name,
            source=source,
            anatomy=anatomy,
            size=size,
            counts=count_dataset_files(path),
            metadata=load_metadata(path),
        ))
    return records


def scan_datasets(update_registry=True):
    records = []
    records.extend(scan_dataset_root(PROJECT_ROOT / "datasets_synthrad2025", "project"))
    records.extend(scan_dataset_root(WORKSPACE_DATASETS, "platform"))

    if update_registry:
        for record in records:
            upsert_dataset(record)
    return records


def _window_to_uint8(array, anatomy):
    min_v, max_v = (-800, 1500) if anatomy in {"thorax", "pelvis", "abdomen"} else (-1000, 2000)
    array = np.clip(array.astype(np.float32), min_v, max_v)
    array = (array - min_v) / (max_v - min_v + 1e-8)
    return np.clip(array * 255, 0, 255).astype(np.uint8)


def _labeled_panel(array, title, anatomy, size=320):
    image = Image.fromarray(_window_to_uint8(array, anatomy)).convert("RGB")
    image.thumbnail((size, size), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size + 34), (12, 16, 22))
    x = (size - image.width) // 2
    y = 34 + (size - image.height) // 2
    canvas.paste(image, (x, y))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    draw.text((10, 9), title, fill=(232, 238, 246), font=font)
    return canvas


def make_qc_preview(dataset, sample_index=None):
    dataset_path = Path(dataset["path"])
    a_files = sorted((dataset_path / "train" / "A").glob("*.npy"))
    b_files = sorted((dataset_path / "train" / "B").glob("*.npy"))
    if not a_files or not b_files:
        raise FileNotFoundError(f"No train/A or train/B npy files found in {dataset_path}")

    if sample_index is None:
        sample_index = random.randint(0, min(len(a_files), len(b_files)) - 1)
    sample_index = max(0, min(sample_index, min(len(a_files), len(b_files)) - 1))

    a_array = np.load(a_files[sample_index])
    b_array = np.load(b_files[sample_index])
    anatomy = dataset.get("anatomy", "thorax")

    a_panel = _labeled_panel(a_array, "A | CBCT", anatomy)
    b_panel = _labeled_panel(b_array, "B | CT", anatomy)
    combined = Image.new("RGB", (a_panel.width + b_panel.width, a_panel.height), (12, 16, 22))
    combined.paste(a_panel, (0, 0))
    combined.paste(b_panel, (a_panel.width, 0))

    WORKSPACE_QC.mkdir(parents=True, exist_ok=True)
    output_path = WORKSPACE_QC / f"{dataset['source']}_{dataset['name']}_{sample_index}.png"
    combined.save(output_path)
    return output_path, {
        "sample_index": sample_index,
        "a_file": str(a_files[sample_index]),
        "b_file": str(b_files[sample_index]),
    }

