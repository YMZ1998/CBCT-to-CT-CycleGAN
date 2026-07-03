import unittest
from pathlib import Path


EXPERIMENTS_PAGE = Path(__file__).resolve().parents[1] / "pages" / "02_Experiments.py"


class ExperimentsPageTests(unittest.TestCase):
    def test_existing_experiments_hide_paths_by_default(self):
        source = EXPERIMENTS_PAGE.read_text(encoding="utf-8")

        self.assertIn("experiment_summary", source)
        self.assertIn('st.expander("实验诊断")', source)
        self.assertIn('"模型已生成"', source)
        self.assertIn('"等待产物"', source)
        self.assertNotIn('f"{run_dir} | latest checkpoint: {latest.exists()}"', source)


if __name__ == "__main__":
    unittest.main()
