from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dataset import normalize
from network.unet import ResUNetGenerator, UNetGenerator


DEFAULT_WINDOWS = {
    "thorax": (-800.0, 1500.0),
    "pelvis": (-800.0, 1500.0),
    "abdomen": (-800.0, 1500.0),
    "brain": (-1000.0, 2000.0),
}


def default_window(anatomy):
    return DEFAULT_WINDOWS.get(str(anatomy).lower(), (-800.0, 1500.0))


def list_pairs(dataset, split):
    dataset_path = Path(dataset["path"])
    a_files = sorted((dataset_path / split / "A").glob("*.npy"))
    b_files = sorted((dataset_path / split / "B").glob("*.npy"))
    pair_count = min(len(a_files), len(b_files))
    return a_files[:pair_count], b_files[:pair_count]


def load_pair(dataset, split, index):
    a_files, b_files = list_pairs(dataset, split)
    if not a_files or not b_files:
        raise FileNotFoundError(f"No paired .npy files found for split: {split}")
    index = max(0, min(int(index), len(a_files) - 1))
    a_path = a_files[index]
    b_path = b_files[index]
    return {
        "index": index,
        "a_path": a_path,
        "b_path": b_path,
        "a": _as_2d(np.load(a_path).astype(np.float32)),
        "b": _as_2d(np.load(b_path).astype(np.float32)),
    }


def _as_2d(array):
    array = np.asarray(array)
    if array.ndim > 2:
        array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D slice, got shape {array.shape}")
    return array


def _font(size=16, bold=False):
    windows_fonts = Path("C:/Windows/Fonts")
    names = (
        [
            windows_fonts / "msyhbd.ttc",
            windows_fonts / "simhei.ttf",
            windows_fonts / "arialbd.ttf",
            "arialbd.ttf",
        ]
        if bold
        else [
            windows_fonts / "msyh.ttc",
            windows_fonts / "simhei.ttf",
            windows_fonts / "simsun.ttc",
            windows_fonts / "arial.ttf",
            "arial.ttf",
        ]
    )
    for name in names:
        try:
            return ImageFont.truetype(str(name), size)
        except OSError:
            continue
    return ImageFont.load_default()


def window_to_unit(array, window_min, window_max):
    array = _as_2d(array).astype(np.float32)
    window_min = float(window_min)
    window_max = float(window_max)
    if window_max <= window_min:
        window_max = window_min + 1.0
    clipped = np.clip(array, window_min, window_max)
    return np.clip((clipped - window_min) / (window_max - window_min), 0.0, 1.0)


def unit_to_rgb(array):
    array = np.clip(_as_2d(array).astype(np.float32), 0.0, 1.0)
    image = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(image, mode="L").convert("RGB")


def hu_to_rgb(array, window_min, window_max):
    return unit_to_rgb(window_to_unit(array, window_min, window_max))


def difference_heatmap(reference, moving, max_value=None):
    reference = _as_2d(reference).astype(np.float32)
    moving = _as_2d(moving).astype(np.float32)
    diff = np.abs(moving - reference)
    if max_value is None:
        max_value = float(np.percentile(diff, 99))
    max_value = max(float(max_value), 1e-6)
    norm = np.clip(diff / max_value, 0.0, 1.0)

    red = np.clip(255 * norm, 0, 255)
    green = np.clip(190 * np.sqrt(norm), 0, 255)
    blue = np.clip(75 * (1.0 - norm), 0, 255)
    rgb = np.stack([red, green, blue], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB"), diff


def blend_units(first, second, alpha=0.5):
    first = np.clip(_as_2d(first).astype(np.float32), 0.0, 1.0)
    second = np.clip(_as_2d(second).astype(np.float32), 0.0, 1.0)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    red = np.clip(second * 255.0, 0, 255)
    green = np.clip(first * 255.0, 0, 255)
    blue = np.clip((first * (1.0 - alpha) + second * alpha) * 255.0, 0, 255)
    return Image.fromarray(np.stack([red, green, blue], axis=-1).astype(np.uint8), mode="RGB")


def labeled_panel(image, title, subtitle="", size=512):
    image = image.convert("RGB")
    image.thumbnail((size, size), Image.Resampling.BILINEAR)
    header_h = 54 if subtitle else 40
    canvas = Image.new("RGB", (size, size + header_h), (13, 18, 29))
    x = (size - image.width) // 2
    y = header_h + (size - image.height) // 2
    canvas.paste(image, (x, y))

    draw = ImageDraw.Draw(canvas)
    draw.text((14, 10), str(title), fill=(245, 248, 255), font=_font(16, bold=True))
    if subtitle:
        draw.text((14, 31), str(subtitle), fill=(169, 179, 196), font=_font(12))
    return canvas


def _draw_tool_icon(draw, x, y, index, fill):
    cx = x + 12
    cy = y + 12
    if index == 0:
        draw.line((cx, cy - 8, cx, cy + 8), fill=fill, width=2)
        draw.line((cx - 8, cy, cx + 8, cy), fill=fill, width=2)
        draw.polygon([(cx, cy - 11), (cx - 4, cy - 6), (cx + 4, cy - 6)], fill=fill)
        draw.polygon([(cx, cy + 11), (cx - 4, cy + 6), (cx + 4, cy + 6)], fill=fill)
        draw.polygon([(cx - 11, cy), (cx - 6, cy - 4), (cx - 6, cy + 4)], fill=fill)
        draw.polygon([(cx + 11, cy), (cx + 6, cy - 4), (cx + 6, cy + 4)], fill=fill)
    elif index in (1, 2):
        draw.ellipse((cx - 7, cy - 7, cx + 5, cy + 5), outline=fill, width=2)
        draw.line((cx + 4, cy + 4, cx + 10, cy + 10), fill=fill, width=2)
        draw.line((cx - 3, cy - 1, cx + 1, cy - 1), fill=fill, width=2)
        if index == 1:
            draw.line((cx - 1, cy - 3, cx - 1, cy + 1), fill=fill, width=2)
    elif index == 3:
        draw.line((cx - 6, cy - 4, cx - 6, cy + 6), fill=fill, width=2)
        draw.line((cx - 2, cy - 8, cx - 2, cy + 7), fill=fill, width=2)
        draw.line((cx + 2, cy - 6, cx + 2, cy + 7), fill=fill, width=2)
        draw.line((cx + 6, cy - 2, cx + 6, cy + 7), fill=fill, width=2)
        draw.arc((cx - 9, cy + 1, cx + 9, cy + 15), 190, 350, fill=fill, width=2)
    elif index == 4:
        draw.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), outline=fill, width=2)
        for dx, dy in ((0, -10), (0, 10), (-10, 0), (10, 0), (-7, -7), (7, -7), (-7, 7), (7, 7)):
            draw.line((cx + dx * 0.65, cy + dy * 0.65, cx + dx, cy + dy), fill=fill, width=1)
    elif index == 5:
        draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), outline=fill, width=2)
        draw.line((cx - 8, cy, cx + 8, cy), fill=fill, width=1)
        draw.line((cx, cy - 8, cx, cy + 8), fill=fill, width=1)
        draw.arc((cx - 5, cy - 8, cx + 5, cy + 8), 80, 280, fill=fill, width=1)
        draw.arc((cx - 5, cy - 8, cx + 5, cy + 8), -100, 100, fill=fill, width=1)
    elif index == 6:
        draw.line((cx - 8, cy + 7, cx + 7, cy - 8), fill=fill, width=2)
        draw.line((cx - 5, cy + 4, cx - 1, cy + 8), fill=fill, width=1)
        draw.line((cx, cy - 1, cx + 4, cy + 3), fill=fill, width=1)
        draw.line((cx + 4, cy - 5, cx + 8, cy - 1), fill=fill, width=1)
    elif index == 7:
        draw.rectangle((cx - 8, cy - 8, cx + 8, cy + 8), outline=fill, width=2)
        draw.line((cx - 3, cy - 8, cx - 3, cy + 8), fill=fill, width=1)
        draw.line((cx + 3, cy - 8, cx + 3, cy + 8), fill=fill, width=1)
        draw.line((cx - 8, cy - 3, cx + 8, cy - 3), fill=fill, width=1)
        draw.line((cx - 8, cy + 3, cx + 8, cy + 3), fill=fill, width=1)
    else:
        for dx in (-6, 0, 6):
            draw.ellipse((cx + dx - 2, cy - 2, cx + dx + 2, cy + 2), fill=fill)


def _crop_content_region(image, heatmap=False):
    array = np.asarray(image.convert("RGB"))
    height, width = array.shape[:2]
    edge = max(8, min(height, width) // 12)
    corners = np.concatenate(
        [
            array[:edge, :edge].reshape(-1, 3),
            array[:edge, -edge:].reshape(-1, 3),
            array[-edge:, :edge].reshape(-1, 3),
            array[-edge:, -edge:].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    background = np.median(corners, axis=0)
    delta = np.linalg.norm(array.astype(np.float32) - background, axis=2)
    gray = array.astype(np.float32).mean(axis=2)
    if heatmap:
        mask = delta > 32.0
    else:
        foreground = gray[gray > 4.0]
        threshold = 20.0
        if foreground.size:
            threshold = max(threshold, float(np.percentile(foreground, 65)) * 0.34)
        mask = gray > threshold

    min_col_pixels = max(6, int(height * 0.035))
    min_row_pixels = max(6, int(width * 0.035))
    rows = np.where(mask.sum(axis=1) >= min_row_pixels)[0]
    cols = np.where(mask.sum(axis=0) >= min_col_pixels)[0]
    if rows.size < height * 0.05 or cols.size < width * 0.05:
        return image

    left, right = int(cols.min()), int(cols.max()) + 1
    top, bottom = int(rows.min()), int(rows.max()) + 1
    crop_w = right - left
    crop_h = bottom - top
    if crop_w < width * 0.12 or crop_h < height * 0.12:
        return image

    pad_x = max(10, int(crop_w * (0.10 if heatmap else 0.14)))
    pad_y = max(10, int(crop_h * (0.10 if heatmap else 0.14)))
    left = max(0, left - pad_x)
    right = min(width, right + pad_x)
    top = max(0, top - pad_y)
    bottom = min(height, bottom + pad_y)

    return image.crop((left, top, right, bottom))


def _center_zoom(image, zoom):
    zoom = float(zoom)
    if zoom <= 1.0:
        return image
    width, height = image.size
    crop_w = max(1, int(width / zoom))
    crop_h = max(1, int(height / zoom))
    left = max(0, (width - crop_w) // 2)
    top = max(0, (height - crop_h) // 2)
    return image.crop((left, top, left + crop_w, top + crop_h))


def clinical_viewer_panel(
    image,
    title,
    subtitle="",
    heatmap=False,
    width=720,
    height=560,
    metadata="512 x 512   |   WW: 1500   WL: -600",
    show_tools=True,
):
    image = _crop_content_region(image.convert("RGB"), heatmap=heatmap)
    if show_tools:
        image = _center_zoom(image, 1.28 if heatmap else 1.42)
    else:
        image = _center_zoom(image, 1.44 if heatmap else 1.72)
    content_left = 80 if show_tools else 14
    content_right = 54 if heatmap else 14
    content_top = 76 if show_tools else 56
    content_bottom = 44 if show_tools else 26
    max_image_w = width - content_left - content_right
    max_image_h = height - content_top - content_bottom
    scale = min(max_image_w / max(image.width, 1), max_image_h / max(image.height, 1))
    image = image.resize(
        (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
        Image.Resampling.LANCZOS,
    )

    canvas = Image.new("RGB", (width, height), (5, 10, 17))
    draw = ImageDraw.Draw(canvas)

    if show_tools:
        toolbar_x, toolbar_y, toolbar_w, toolbar_h = 14, 58, 46, height - 72
        draw.rounded_rectangle(
            (toolbar_x, toolbar_y, toolbar_x + toolbar_w, toolbar_y + toolbar_h),
            radius=8,
            fill=(18, 31, 46),
        )
        for idx in range(9):
            y = toolbar_y + 22 + idx * 42
            _draw_tool_icon(draw, toolbar_x + 11, y - 2, idx, (218, 231, 244))

    title_x = content_left + 6
    title_y = 24 if show_tools else 18
    meta_y = 50 if show_tools else 39
    draw.text((title_x, title_y), str(title), fill=(247, 250, 255), font=_font(18, bold=True))
    if subtitle:
        draw.text((title_x, meta_y), str(subtitle), fill=(157, 171, 189), font=_font(13))
    if metadata:
        draw.text((title_x + 72, meta_y), str(metadata), fill=(135, 150, 169), font=_font(13))

    image_x = content_left + (width - content_left - content_right - image.width) // 2
    image_y = content_top + (height - content_top - content_bottom - image.height) // 2
    canvas.paste(image, (image_x, image_y))

    cx = content_left + (width - content_left - content_right) // 2
    cy = content_top + (height - content_top - content_bottom) // 2
    draw.text((cx - 5, content_top + 8), "A", fill=(242, 247, 255), font=_font(15, bold=True))
    draw.text((cx - 5, height - content_bottom + 4), "P", fill=(242, 247, 255), font=_font(15, bold=True))
    draw.text((content_left + 4, cy - 8), "R", fill=(242, 247, 255), font=_font(15, bold=True))
    draw.text((width - 42, cy - 8), "L", fill=(242, 247, 255), font=_font(15, bold=True))

    if heatmap:
        legend_x, legend_y, legend_h = width - 42, 152, 150
        for offset in range(legend_h):
            t = 1.0 - offset / max(legend_h - 1, 1)
            if t > 0.66:
                color = (255, int(255 * (1 - (t - 0.66) / 0.34)), 0)
            elif t > 0.33:
                color = (int(255 * ((t - 0.33) / 0.33)), 255, int(255 * (1 - (t - 0.33) / 0.33)))
            else:
                color = (0, int(255 * (t / 0.33)), 255)
            draw.line((legend_x, legend_y + offset, legend_x + 12, legend_y + offset), fill=color)
        draw.text((legend_x - 2, legend_y - 28), "高", fill=(238, 244, 250), font=_font(12, bold=True))
        draw.text((legend_x - 2, legend_y + legend_h + 8), "低", fill=(238, 244, 250), font=_font(12, bold=True))

    return canvas


def compose_panels(panels, gap=10, background=(244, 247, 251)):
    if not panels:
        raise ValueError("No panels to compose")
    width = sum(panel.width for panel in panels) + gap * (len(panels) - 1)
    height = max(panel.height for panel in panels)
    canvas = Image.new("RGB", (width, height), background)
    x = 0
    for panel in panels:
        canvas.paste(panel, (x, 0))
        x += panel.width + gap
    return canvas


def image_to_png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def raw_pair_view(pair, anatomy, window_min, window_max, alpha=0.5, size=512):
    real_a = window_to_unit(pair["a"], window_min, window_max)
    real_b = window_to_unit(pair["b"], window_min, window_max)
    overlay = blend_units(real_a, real_b, alpha=alpha)
    heatmap, diff = difference_heatmap(pair["a"], pair["b"])
    stats = metric_stats(pair["b"], pair["a"], data_range=max(float(window_max) - float(window_min), 1.0))

    panels = [
        labeled_panel(unit_to_rgb(real_a), "real_A | CBCT", Path(pair["a_path"]).name, size=size),
        labeled_panel(unit_to_rgb(real_b), "real_B | CT", Path(pair["b_path"]).name, size=size),
        labeled_panel(overlay, "Overlay", "green=CBCT, red=CT", size=size),
        labeled_panel(heatmap, "Abs diff", f"p99={np.percentile(diff, 99):.1f} HU", size=size),
    ]
    return panels, stats


def normalized_result_view(real_a_hu, fake_b_unit, real_b_hu, anatomy, alpha=0.5, size=512):
    real_a_unit = normalize(real_a_hu, anatomy)
    real_b_unit = normalize(real_b_hu, anatomy)
    fake_b_unit = np.clip(_as_2d(fake_b_unit).astype(np.float32), 0.0, 1.0)
    overlay = blend_units(real_b_unit, fake_b_unit, alpha=alpha)
    heatmap, diff = difference_heatmap(real_b_unit, fake_b_unit)
    stats = metric_stats(real_b_unit, fake_b_unit, data_range=1.0)

    panels = [
        labeled_panel(unit_to_rgb(real_a_unit), "real_A | CBCT", "model input", size=size),
        labeled_panel(unit_to_rgb(fake_b_unit), "fake_B | generated CT", "model output", size=size),
        labeled_panel(unit_to_rgb(real_b_unit), "real_B | CT", "target", size=size),
        labeled_panel(heatmap, "Abs diff", f"p99={np.percentile(diff, 99):.4f}", size=size),
        labeled_panel(overlay, "Overlay", "green=CT, red=fake CT", size=size),
    ]
    return panels, stats


def metric_stats(reference, moving, data_range=1.0):
    reference = _as_2d(reference).astype(np.float32)
    moving = _as_2d(moving).astype(np.float32)
    delta = moving - reference
    mae = float(np.mean(np.abs(delta)))
    rmse = float(np.sqrt(np.mean(delta * delta)))
    max_abs = float(np.max(np.abs(delta)))
    data_range = max(float(data_range), 1e-6)
    psnr = float("inf") if rmse <= 1e-12 else float(20.0 * np.log10(data_range / rmse))
    return {
        "mae": mae,
        "rmse": rmse,
        "max_abs": max_abs,
        "psnr": psnr,
    }


def _build_generator(generator, ngf):
    if generator == "resunet":
        return ResUNetGenerator(1, 1, ngf=ngf)
    return UNetGenerator(1, 1, ngf=ngf)


def infer_fake_ct(experiment, real_a_hu, anatomy, device="auto"):
    import torch

    config = experiment.get("config", {})
    run_dir = Path(experiment["run_dir"])
    weights_path = run_dir / "netG_A2B.pth"
    if not weights_path.exists():
        raise FileNotFoundError(f"Generator checkpoint not found: {weights_path}")

    if device == "auto":
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(device)

    model = _build_generator(config.get("generator", "resunet"), int(config.get("ngf", 16)))
    state_dict = torch.load(weights_path, map_location=torch_device, weights_only=False)
    model.load_state_dict(state_dict)
    model.to(torch_device)
    model.eval()

    real_a_unit = normalize(real_a_hu.astype(np.float32), anatomy)
    model_input = torch.from_numpy(real_a_unit * 2.0 - 1.0).unsqueeze(0).unsqueeze(0).float().to(torch_device)
    with torch.inference_mode():
        fake_b = model(model_input).squeeze().detach().cpu().numpy()
    return np.clip((fake_b + 1.0) / 2.0, 0.0, 1.0)
