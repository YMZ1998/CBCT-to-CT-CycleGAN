import base64
import math

import numpy as np


def _crop_common_volume(first, second):
    first = np.asarray(first, dtype=np.float32)
    second = np.asarray(second, dtype=np.float32)
    common_shape = tuple(min(a, b) for a, b in zip(first.shape[:3], second.shape[:3]))
    slices = tuple(slice(0, size) for size in common_shape)
    return first[slices], second[slices]


def _to_axial_zyx(volume):
    volume = np.asarray(volume, dtype=np.float32)
    return np.ascontiguousarray(np.transpose(volume, (2, 1, 0)))


def _encode_int16(volume_zyx):
    clipped = np.clip(np.rint(volume_zyx), np.iinfo(np.int16).min, np.iinfo(np.int16).max).astype("<i2", copy=False)
    return base64.b64encode(np.ascontiguousarray(clipped).tobytes()).decode("ascii")


def _window_to_unit(volume, window_min, window_max):
    window_min = float(window_min)
    window_max = float(window_max)
    if window_max <= window_min:
        window_max = window_min + 1.0
    clipped = np.clip(volume.astype(np.float32), window_min, window_max)
    return np.clip((clipped - window_min) / (window_max - window_min), 0.0, 1.0)


def _metric_mask(cbct_unit, ct_unit, min_pixels):
    mask = np.maximum(cbct_unit, ct_unit) > 0.035
    if int(mask.sum()) < int(min_pixels):
        return np.ones(cbct_unit.shape, dtype=bool)
    return mask


def _ssim(reference, moving, mask=None, data_range=1.0):
    reference = reference.astype(np.float64)
    moving = moving.astype(np.float64)
    if mask is not None:
        reference = reference[mask]
        moving = moving[mask]
    if reference.size == 0:
        return 0.0

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ref_mean = float(reference.mean())
    mov_mean = float(moving.mean())
    ref_var = float(((reference - ref_mean) ** 2).mean())
    mov_var = float(((moving - mov_mean) ** 2).mean())
    covariance = float(((reference - ref_mean) * (moving - mov_mean)).mean())
    denominator = (ref_mean**2 + mov_mean**2 + c1) * (ref_var + mov_var + c2)
    if denominator <= 1e-12:
        return 1.0 if np.allclose(reference, moving) else 0.0
    return float(((2 * ref_mean * mov_mean + c1) * (2 * covariance + c2)) / denominator)


def _metric_row(cbct_hu, ct_hu, cbct_unit, ct_unit, min_pixels):
    mask = _metric_mask(cbct_unit, ct_unit, min_pixels=min_pixels)
    hu_delta = (ct_hu.astype(np.float32) - cbct_hu.astype(np.float32))[mask]
    unit_delta = (ct_unit.astype(np.float32) - cbct_unit.astype(np.float32))[mask]
    rmse_unit = float(np.sqrt(np.mean(unit_delta * unit_delta)))
    psnr = 99.0 if rmse_unit <= 1e-12 else float(20.0 * math.log10(1.0 / rmse_unit))
    return {
        "ssim": round(_ssim(cbct_unit, ct_unit, mask=mask, data_range=1.0), 6),
        "mae_hu": round(float(np.mean(np.abs(hu_delta))), 6),
        "rmse_hu": round(float(np.sqrt(np.mean(hu_delta * hu_delta))), 6),
        "psnr_db": round(psnr, 6),
    }


def _slice_stats(cbct_hu_zyx, ct_hu_zyx, cbct_unit_zyx, ct_unit_zyx):
    rows = []
    for index in range(cbct_hu_zyx.shape[0]):
        rows.append(
            _metric_row(
                cbct_hu_zyx[index],
                ct_hu_zyx[index],
                cbct_unit_zyx[index],
                ct_unit_zyx[index],
                min_pixels=64,
            )
        )
    return rows


def build_canvas_payload(cbct_volume, ct_volume, spacing, window_min, window_max):
    cbct, ct = _crop_common_volume(cbct_volume, ct_volume)
    cbct_zyx = _to_axial_zyx(cbct)
    ct_zyx = _to_axial_zyx(ct)
    cbct_unit_zyx = _window_to_unit(cbct_zyx, window_min, window_max)
    ct_unit_zyx = _window_to_unit(ct_zyx, window_min, window_max)
    diff_hu = np.abs(ct_zyx.astype(np.float32) - cbct_zyx.astype(np.float32))
    heat_max = float(np.percentile(diff_hu, 99))
    if heat_max <= 1e-6:
        heat_max = 1.0

    spacing = tuple(float(v) for v in spacing[:3])
    return {
        "shape": {"width": int(cbct_zyx.shape[2]), "height": int(cbct_zyx.shape[1]), "slices": int(cbct_zyx.shape[0])},
        "spacing": {"x": spacing[0], "y": spacing[1], "z": spacing[2]},
        "cbct": _encode_int16(cbct_zyx),
        "ct": _encode_int16(ct_zyx),
        "window": {"wl": float((window_min + window_max) / 2.0), "ww": float(window_max - window_min)},
        "huRange": {"min": float(min(cbct.min(), ct.min())), "max": float(max(cbct.max(), ct.max()))},
        "heatMaxHu": round(heat_max, 6),
        "sliceStats": _slice_stats(cbct_zyx, ct_zyx, cbct_unit_zyx, ct_unit_zyx),
        "volumeStats": _metric_row(cbct_zyx, ct_zyx, cbct_unit_zyx, ct_unit_zyx, min_pixels=256),
    }
