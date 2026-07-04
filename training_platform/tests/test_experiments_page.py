import unittest
from pathlib import Path


EXPERIMENTS_PAGE = Path(__file__).resolve().parents[1] / "pages" / "02_Experiments.py"


class ExperimentsPageTests(unittest.TestCase):
    def test_existing_experiments_hide_paths_by_default(self):
        source = EXPERIMENTS_PAGE.read_text(encoding="utf-8")

        self.assertIn("experiment_summary", source)
        self.assertIn("experiment_dataset_name", source)
        self.assertIn('st.expander("实验诊断")', source)
        self.assertIn('"模型已生成"', source)
        self.assertIn('"等待产物"', source)
        self.assertNotIn('f"{run_dir} | latest checkpoint: {latest.exists()}"', source)
        self.assertNotIn('dataset_label = config_summary.get("dataset_id", "未绑定数据")', source)

    def test_training_form_hides_advanced_options_by_default(self):
        source = EXPERIMENTS_PAGE.read_text(encoding="utf-8")

        self.assertIn('dataset_options = {item["name"]: item for item in datasets}', source)
        self.assertIn('with st.expander("高级参数")', source)
        self.assertIn('col5, col6, col7 = st.columns(3)', source)
        self.assertIn('col8, col9, col10 = st.columns(3)', source)
        self.assertNotIn('f"{item[\'name\']} ({item[\'source\']})"', source)
        self.assertNotIn('col5, col6, col7, col8 = st.columns(4)', source)
        self.assertNotIn('col9, col10, col11 = st.columns(3)', source)

    def test_training_form_uses_chinese_default_labels(self):
        source = EXPERIMENTS_PAGE.read_text(encoding="utf-8")

        self.assertIn('"默认批量"', source)
        self.assertIn('number_input("批量大小"', source)
        self.assertIn('st.checkbox("关闭实时面板"', source)
        self.assertNotIn('"默认 batch"', source)
        self.assertNotIn('number_input("Batch size"', source)
        self.assertNotIn('st.checkbox("关闭 Visdom"', source)


if __name__ == "__main__":
    unittest.main()
