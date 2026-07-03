from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from dataset import normalize
from network.unet import ResUNetGenerator, UNetGenerator


def _build_generator(generator, ngf):
    if generator == "resunet":
        return ResUNetGenerator(1, 1, ngf=ngf)
    return UNetGenerator(1, 1, ngf=ngf)


def _to_uint8(array):
    return np.clip(array * 255, 0, 255).astype(np.uint8)


def _panel(array, label, size=256):
    image = Image.fromarray(_to_uint8(array)).convert("RGB")
    image.thumbnail((size, size), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size + 32), (12, 16, 22))
    canvas.paste(image, ((size - image.width) // 2, 32 + (size - image.height) // 2))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    draw.text((10, 8), label, fill=(232, 238, 246), font=font)
    return canvas


def _compose_preview(real_a, fake_b, real_b, output_path):
    panels = [
        _panel(real_a, "real_A | CBCT"),
        _panel(fake_b, "fake_B | pseudo CT"),
        _panel(real_b, "real_B | CT"),
    ]
    combined = Image.new("RGB", (sum(panel.width for panel in panels), panels[0].height), (12, 16, 22))
    x = 0
    for panel in panels:
        combined.paste(panel, (x, 0))
        x += panel.width
    combined.save(output_path)


def generate_run_preview(experiment, dataset, count=3, device="auto"):
    config = experiment["config"]
    run_dir = Path(experiment["run_dir"])
    weights_path = run_dir / "netG_A2B.pth"
    if not weights_path.exists():
        raise FileNotFoundError(f"Generator checkpoint not found: {weights_path}")

    dataset_path = Path(dataset["path"])
    a_files = sorted((dataset_path / "train" / "A").glob("*.npy"))
    b_files = sorted((dataset_path / "train" / "B").glob("*.npy"))
    if not a_files or not b_files:
        raise FileNotFoundError(f"No train/A or train/B npy files found in {dataset_path}")

    if device == "auto":
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(device)

    model = _build_generator(config.get("generator", "resunet"), int(config.get("ngf", 16)))
    state_dict = torch.load(weights_path, map_location=torch_device, weights_only=False)
    model.load_state_dict(state_dict)
    model.to(torch_device)
    model.eval()

    output_dir = run_dir / "preview"
    output_dir.mkdir(parents=True, exist_ok=True)
    anatomy = config.get("anatomy", dataset.get("anatomy", "thorax"))

    saved = []
    max_count = min(count, len(a_files), len(b_files))
    indices = np.linspace(0, min(len(a_files), len(b_files)) - 1, max_count, dtype=int)
    with torch.inference_mode():
        for preview_idx, sample_idx in enumerate(indices):
            real_a_hu = np.load(a_files[int(sample_idx)]).astype(np.float32)
            real_b_hu = np.load(b_files[int(sample_idx)]).astype(np.float32)
            real_a = normalize(real_a_hu, anatomy)
            real_b = normalize(real_b_hu, anatomy)
            model_input = torch.from_numpy(real_a * 2 - 1).unsqueeze(0).unsqueeze(0).float().to(torch_device)
            fake_b = model(model_input).squeeze().detach().cpu().numpy()
            fake_b = (fake_b + 1.0) / 2.0
            output_path = output_dir / f"preview_{preview_idx:02d}_{Path(a_files[int(sample_idx)]).stem}.png"
            _compose_preview(real_a, np.clip(fake_b, 0, 1), real_b, output_path)
            saved.append(str(output_path))
    return saved

