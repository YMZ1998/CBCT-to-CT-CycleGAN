import unittest
from pathlib import Path


PREVIEW_CORE = Path(__file__).resolve().parents[1] / "core" / "preview.py"
COMPARE_CORE = Path(__file__).resolve().parents[1] / "core" / "compare.py"


class PreviewLabelTests(unittest.TestCase):
    def test_generated_previews_use_product_labels(self):
        preview_source = PREVIEW_CORE.read_text(encoding="utf-8")
        compare_source = COMPARE_CORE.read_text(encoding="utf-8")
        combined = preview_source + compare_source

        self.assertIn('"CBCT"', combined)
        self.assertIn('"CT 输出"', combined)
        self.assertIn('"CT"', combined)
        self.assertNotIn("real_A | CBCT", combined)
        self.assertNotIn("fake_B | pseudo CT", combined)
        self.assertNotIn("fake_B | generated CT", combined)
        self.assertNotIn("real_B | CT", combined)


if __name__ == "__main__":
    unittest.main()
