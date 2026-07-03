import base64
import unittest

import numpy as np

from training_platform.core.viewer_payload import build_canvas_payload


def _decode_int16(encoded):
    return np.frombuffer(base64.b64decode(encoded), dtype="<i2")


class CanvasPayloadTests(unittest.TestCase):
    def test_payload_preserves_axial_orientation_and_spacing(self):
        cbct = np.arange(2 * 3 * 2, dtype=np.float32).reshape(2, 3, 2)
        ct = cbct + 10

        payload = build_canvas_payload(cbct, ct, spacing=(0.5, 0.75, 2.0), window_min=-100, window_max=100)

        self.assertEqual(payload["shape"], {"width": 2, "height": 3, "slices": 2})
        self.assertEqual(payload["spacing"], {"x": 0.5, "y": 0.75, "z": 2.0})
        decoded = _decode_int16(payload["cbct"])
        expected_first_slice = cbct[:, :, 0].T.astype("<i2").reshape(-1)
        np.testing.assert_array_equal(decoded[:6], expected_first_slice)

    def test_payload_metrics_are_real_hu_values(self):
        cbct = np.zeros((2, 2, 2), dtype=np.float32)
        ct = np.full((2, 2, 2), 20.0, dtype=np.float32)

        payload = build_canvas_payload(cbct, ct, spacing=(1.0, 1.0, 1.0), window_min=-100, window_max=100)

        self.assertEqual(payload["sliceStats"][0]["mae_hu"], 20.0)
        self.assertEqual(payload["volumeStats"]["mae_hu"], 20.0)
        self.assertGreater(payload["heatMaxHu"], 0.0)


if __name__ == "__main__":
    unittest.main()
