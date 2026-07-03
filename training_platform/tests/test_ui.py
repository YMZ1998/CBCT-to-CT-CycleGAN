import unittest
from pathlib import Path

from training_platform.core.ui import status_badge

UI_SOURCE = Path(__file__).resolve().parents[1] / "core" / "ui.py"


class UiTests(unittest.TestCase):
    def test_status_badge_uses_readable_chinese_labels(self):
        expectations = {
            "running": "运行中",
            "starting": "启动中",
            "completed": "已完成",
            "failed": "失败",
            "stopping": "停止中",
            "stopped": "已停止",
        }

        for status, label in expectations.items():
            with self.subTest(status=status):
                self.assertIn(label, status_badge(status))
                self.assertNotIn(f">{status}<", status_badge(status))

    def test_global_shell_uses_compact_spacing(self):
        source = UI_SOURCE.read_text(encoding="utf-8")

        self.assertIn("height: 44px;", source)
        self.assertIn("padding: 8px 12px;", source)
        self.assertIn("gap: 6px;", source)
        self.assertIn("min-height: 60px;", source)
        self.assertIn("padding: 7px 10px;", source)
        self.assertIn("min-height: 2rem;", source)
        self.assertIn("margin-top: -21px !important;", source)
        self.assertNotIn("margin-top: -34px !important;", source)


if __name__ == "__main__":
    unittest.main()
