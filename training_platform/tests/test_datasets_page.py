import unittest
from pathlib import Path


DATASETS_PAGE = Path(__file__).resolve().parents[1] / "pages" / "01_Datasets.py"


class DatasetsPageTests(unittest.TestCase):
    def test_datasets_use_business_rows_by_default(self):
        source = DATASETS_PAGE.read_text(encoding="utf-8")

        self.assertIn("run_row", source)
        self.assertIn("dataset_summary", source)
        self.assertIn("dataset_diagnostics", source)
        self.assertIn('st.expander("数据诊断")', source)
        self.assertIn('"格式", "value": "已转换"', source)
        self.assertIn('"help": "标准切片"', source)
        self.assertNotIn('"value": "NPY"', source)
        self.assertNotIn('"help": "train/A train/B"', source)
        self.assertNotIn("st.dataframe(pd.DataFrame(rows)", source)
        self.assertNotIn('"path": display_path(dataset["path"])', source)

    def test_datasets_hide_source_specific_copy_by_default(self):
        source = DATASETS_PAGE.read_text(encoding="utf-8")

        self.assertIn('page_header("数据管理")', source)
        self.assertIn('section_header("数据准备")', source)
        self.assertIn('st.expander("接入参数")', source)
        self.assertNotIn("synthRAD Task2", source)
        self.assertNotIn('section_header("可用数据集",', source)
        self.assertNotIn('f"{item[\'name\']} ({item[\'source\']})"', source)


if __name__ == "__main__":
    unittest.main()
