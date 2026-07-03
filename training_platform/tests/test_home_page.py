import unittest
from pathlib import Path


HOME_PAGE = Path(__file__).resolve().parents[1] / "app.py"


class HomePageTests(unittest.TestCase):
    def test_requirements_check_uses_project_root(self):
        source = HOME_PAGE.read_text(encoding="utf-8")

        self.assertIn("PROJECT_ROOT", source)
        self.assertIn('PROJECT_ROOT / "training_platform" / "requirements.txt"', source)
        self.assertNotIn('Path("training_platform/requirements.txt")', source)

    def test_recent_tasks_hide_backend_columns(self):
        source = HOME_PAGE.read_text(encoding="utf-8")

        self.assertIn("run_row(", source)
        self.assertIn("任务类型", source)
        self.assertNotIn('"pid": job.get("pid")', source)
        self.assertNotIn('st.dataframe(pd.DataFrame(job_rows)', source)

    def test_recent_tasks_use_business_titles(self):
        source = HOME_PAGE.read_text(encoding="utf-8")

        self.assertIn("task_titles =", source)
        self.assertIn('"train": "模型训练"', source)
        self.assertIn('"onnx": "模型导出"', source)
        self.assertIn("task_titles.get", source)
        self.assertNotIn('title = job.get("title") or kind', source)


if __name__ == "__main__":
    unittest.main()
