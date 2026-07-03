import unittest
from pathlib import Path


ARTIFACTS_PAGE = Path(__file__).resolve().parents[1] / "pages" / "04_Artifacts.py"


class ArtifactsPageTests(unittest.TestCase):
    def test_artifacts_hide_paths_behind_diagnostics(self):
        source = ARTIFACTS_PAGE.read_text(encoding="utf-8")

        self.assertIn("artifact_labels =", source)
        self.assertIn('"latest.pth": "最新模型"', source)
        self.assertIn('"netG_A2B.pth": "CBCT→CT 生成器"', source)
        self.assertIn("run_row", source)
        self.assertIn("st.expander(\"产物诊断\")", source)
        self.assertNotIn('st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)', source)

    def test_exported_onnx_uses_business_table(self):
        source = ARTIFACTS_PAGE.read_text(encoding="utf-8")

        self.assertIn("onnx_rows", source)
        self.assertIn('"模型文件"', source)
        self.assertIn("st.expander(\"ONNX 诊断\")", source)
        self.assertNotIn('"path": str(path)', source)


if __name__ == "__main__":
    unittest.main()
