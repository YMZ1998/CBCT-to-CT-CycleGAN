import base64
import hashlib
import json
import shutil
from pathlib import Path


DEFAULT_URL_PREFIX = "/app/static/viewer_payloads"
DEFAULT_KEEP = 3
PAYLOAD_SCHEMA_VERSION = 2


def viewer_payload_signature(cbct_stamp, ct_stamp, render_version, shape):
    value = f"{cbct_stamp}:{ct_stamp}:{render_version}:{shape}"
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:16]


def cleanup_viewer_payloads(payload_root, active_signature, keep=DEFAULT_KEEP):
    payload_root = Path(payload_root)
    if not payload_root.exists():
        return

    for legacy_file in payload_root.glob("compare_*.json"):
        legacy_file.unlink(missing_ok=True)

    for tmp_dir in payload_root.glob(".*.tmp"):
        if tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    payload_dirs = [
        path
        for path in payload_root.iterdir()
        if path.is_dir() and not path.name.startswith(".") and (path / "meta.json").exists()
    ]
    payload_dirs.sort(key=lambda path: path.stat().st_mtime, reverse=True)

    protected = {active_signature}
    protected.update(path.name for path in payload_dirs[: max(int(keep), 1)])
    for payload_dir in payload_dirs:
        if payload_dir.name not in protected:
            shutil.rmtree(payload_dir, ignore_errors=True)


def _payload_cache_is_valid(meta_path, cbct_path, ct_path, signature, shape, url_prefix):
    if not meta_path.exists() or not cbct_path.exists() or not ct_path.exists():
        return False
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    voxels = int(shape["width"] * shape["height"] * shape["slices"])
    expected_bytes = voxels * 2
    prefix = str(url_prefix).rstrip("/")
    binary = metadata.get("binary") or {}
    try:
        return (
            metadata.get("schemaVersion") == PAYLOAD_SCHEMA_VERSION
            and metadata.get("cbctUrl") == f"{prefix}/{signature}/cbct.i16"
            and metadata.get("ctUrl") == f"{prefix}/{signature}/ct.i16"
            and binary.get("dtype") == "int16-le"
            and int(binary.get("voxels", -1)) == voxels
            and int(binary.get("cbctBytes", -1)) == expected_bytes
            and int(binary.get("ctBytes", -1)) == expected_bytes
            and cbct_path.stat().st_size == expected_bytes
            and ct_path.stat().st_size == expected_bytes
        )
    except (OSError, TypeError, ValueError):
        return False


def write_viewer_payload(payload, cbct_stamp, ct_stamp, payload_root, render_version, url_prefix=DEFAULT_URL_PREFIX, keep=DEFAULT_KEEP):
    payload_root = Path(payload_root)
    signature = viewer_payload_signature(cbct_stamp, ct_stamp, render_version, payload["shape"])
    payload_dir = payload_root / signature
    meta_path = payload_dir / "meta.json"
    cbct_path = payload_dir / "cbct.i16"
    ct_path = payload_dir / "ct.i16"

    if not _payload_cache_is_valid(meta_path, cbct_path, ct_path, signature, payload["shape"], url_prefix):
        payload_root.mkdir(parents=True, exist_ok=True)
        tmp_dir = payload_root / f".{signature}.tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        try:
            cbct_bytes = base64.b64decode(payload["cbct"], validate=True)
            ct_bytes = base64.b64decode(payload["ct"], validate=True)
            metadata = {key: value for key, value in payload.items() if key not in {"cbct", "ct"}}
            voxels = int(payload["shape"]["width"] * payload["shape"]["height"] * payload["shape"]["slices"])
            expected_bytes = voxels * 2
            if len(cbct_bytes) != expected_bytes or len(ct_bytes) != expected_bytes:
                raise ValueError(
                    "viewer payload binary length mismatch: "
                    f"expected {expected_bytes} bytes, "
                    f"got cbct={len(cbct_bytes)} bytes and ct={len(ct_bytes)} bytes"
                )
            prefix = str(url_prefix).rstrip("/")
            metadata["schemaVersion"] = PAYLOAD_SCHEMA_VERSION
            metadata["cbctUrl"] = f"{prefix}/{signature}/cbct.i16"
            metadata["ctUrl"] = f"{prefix}/{signature}/ct.i16"
            metadata["binary"] = {
                "dtype": "int16-le",
                "voxels": voxels,
                "cbctBytes": expected_bytes,
                "ctBytes": expected_bytes,
            }

            (tmp_dir / "cbct.i16").write_bytes(cbct_bytes)
            (tmp_dir / "ct.i16").write_bytes(ct_bytes)
            (tmp_dir / "meta.json").write_text(
                json.dumps(metadata, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )

            if payload_dir.exists():
                shutil.rmtree(payload_dir, ignore_errors=True)
            payload_dir.mkdir(parents=True, exist_ok=True)
            (tmp_dir / "cbct.i16").replace(cbct_path)
            (tmp_dir / "ct.i16").replace(ct_path)
            (tmp_dir / "meta.json").replace(meta_path)
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

    cleanup_viewer_payloads(payload_root, signature, keep=keep)
    return f"{str(url_prefix).rstrip('/')}/{signature}/meta.json"
