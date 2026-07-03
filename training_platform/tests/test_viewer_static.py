import base64
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training_platform.core.viewer_static import cleanup_viewer_payloads, write_viewer_payload


def _encoded(values):
    return base64.b64encode(np.asarray(values, dtype="<i2").tobytes()).decode("ascii")


def _payload():
    return {
        "shape": {"width": 2, "height": 2, "slices": 1},
        "spacing": {"x": 1.0, "y": 1.0, "z": 1.0},
        "window": {"wl": 0.0, "ww": 100.0},
        "sliceStats": [],
        "volumeStats": {},
        "heatMaxHu": 10.0,
        "cbct": _encoded([1, 2, 3, 4]),
        "ct": _encoded([5, 6, 7, 8]),
    }


class ViewerStaticPayloadTests(unittest.TestCase):
    def test_write_payload_splits_metadata_and_binary_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            url = write_viewer_payload(_payload(), 11, 22, root, render_version=8, url_prefix="/static-test")
            payload_dir = root / url.split("/")[-2]
            meta = json.loads((payload_dir / "meta.json").read_text(encoding="utf-8"))

            self.assertEqual(url, f"/static-test/{payload_dir.name}/meta.json")
            self.assertEqual(meta["schemaVersion"], 2)
            self.assertNotIn("cbct", meta)
            self.assertNotIn("ct", meta)
            self.assertEqual(meta["binary"]["dtype"], "int16-le")
            self.assertEqual(meta["binary"]["voxels"], 4)
            self.assertEqual(meta["binary"]["cbctBytes"], 8)
            self.assertEqual(meta["binary"]["ctBytes"], 8)
            np.testing.assert_array_equal(np.frombuffer((payload_dir / "cbct.i16").read_bytes(), dtype="<i2"), [1, 2, 3, 4])
            np.testing.assert_array_equal(np.frombuffer((payload_dir / "ct.i16").read_bytes(), dtype="<i2"), [5, 6, 7, 8])

    def test_write_payload_rewrites_invalid_existing_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            url = write_viewer_payload(_payload(), 11, 22, root, render_version=8, url_prefix="/static-test")
            payload_dir = root / url.split("/")[-2]
            (payload_dir / "meta.json").write_text("{}", encoding="utf-8")
            (payload_dir / "cbct.i16").write_bytes(b"bad")

            write_viewer_payload(_payload(), 11, 22, root, render_version=8, url_prefix="/static-test")
            meta = json.loads((payload_dir / "meta.json").read_text(encoding="utf-8"))

            self.assertEqual(meta["schemaVersion"], 2)
            self.assertEqual((payload_dir / "cbct.i16").stat().st_size, 8)
            np.testing.assert_array_equal(np.frombuffer((payload_dir / "cbct.i16").read_bytes(), dtype="<i2"), [1, 2, 3, 4])

    def test_write_payload_cleans_tmp_dir_after_invalid_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = _payload()
            payload["cbct"] = "not-valid-base64"

            with self.assertRaises(Exception):
                write_viewer_payload(payload, 11, 22, root, render_version=8, url_prefix="/static-test")

            self.assertEqual(list(root.glob(".*.tmp")), [])

    def test_write_payload_rejects_binary_length_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = _payload()
            payload["ct"] = _encoded([5])

            with self.assertRaises(ValueError):
                write_viewer_payload(payload, 11, 22, root, render_version=8, url_prefix="/static-test")

            self.assertEqual(list(root.glob(".*.tmp")), [])
            self.assertEqual([path for path in root.iterdir() if path.is_dir()], [])

    def test_cleanup_removes_legacy_tmp_and_stale_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "compare_old.json").write_text("{}", encoding="utf-8")
            tmp_dir = root / ".stale.tmp"
            tmp_dir.mkdir()
            (tmp_dir / "x").write_text("tmp", encoding="utf-8")

            for index in range(4):
                payload_dir = root / f"payload{index}"
                payload_dir.mkdir()
                (payload_dir / "meta.json").write_text("{}", encoding="utf-8")
                os.utime(payload_dir, (100 + index, 100 + index))

            cleanup_viewer_payloads(root, "payload0", keep=2)

            self.assertFalse((root / "compare_old.json").exists())
            self.assertFalse(tmp_dir.exists())
            self.assertTrue((root / "payload0").exists())
            self.assertTrue((root / "payload3").exists())
            self.assertTrue((root / "payload2").exists())
            self.assertFalse((root / "payload1").exists())


if __name__ == "__main__":
    unittest.main()
