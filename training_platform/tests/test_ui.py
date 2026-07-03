import unittest

from training_platform.core.ui import status_badge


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


if __name__ == "__main__":
    unittest.main()
