import unittest
from pathlib import Path


ARTIFACTS_PAGE = Path(__file__).resolve().parents[1] / "pages" / "04_Artifacts.py"


class ArtifactsPageTests(unittest.TestCase):
    def test_artifacts_hide_paths_behind_diagnostics(self):
        source = ARTIFACTS_PAGE.read_text(encoding="utf-8")

        self.assertIn("artifact_rows =", source)
        self.assertIn('"CT 重建模型"', source)
        self.assertIn('"训练恢复点"', source)
        self.assertIn("run_row", source)
        self.assertIn("st.expander(\"产物诊断\")", source)
        self.assertNotIn("判别器", source)
        self.assertNotIn("CBCT→CT 生成器", source)
        self.assertNotIn("CT→CBCT 生成器", source)
        self.assertNotIn('st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)', source)

    def test_exported_models_use_business_rows(self):
        source = ARTIFACTS_PAGE.read_text(encoding="utf-8")

        self.assertIn("export_rows", source)
        self.assertIn('"安装端模型"', source)
        self.assertIn("run_row(export_title", source)
        self.assertIn("run_row(export_title, f\"导出模型 · {row['大小 MB']} MB\"", source)
        self.assertIn("st.expander(\"导出诊断\")", source)
        self.assertNotIn("类型 导出模型", source)
        self.assertNotIn(" · 大小 ", source)
        self.assertNotIn("st.dataframe(pd.DataFrame(onnx_rows)", source)
        self.assertNotIn('"path": str(path)', source)

    def test_artifacts_default_copy_uses_product_language(self):
        source = ARTIFACTS_PAGE.read_text(encoding="utf-8")

        self.assertIn('page_header("模型产物")', source)
        self.assertIn('section_header("模型文件")', source)
        self.assertIn('section_header("模型导出")', source)
        self.assertIn('st.button("开始导出"', source)
        self.assertIn('st.markdown("### 已导出模型")', source)
        self.assertNotIn('section_header("Checkpoint"', source)
        self.assertNotIn('section_header("ONNX 导出"', source)
        self.assertNotIn('page_header(\\n    "模型产物",', source)

    def test_preview_images_hide_internal_file_names(self):
        source = ARTIFACTS_PAGE.read_text(encoding="utf-8")

        self.assertIn("preview_captions", source)
        self.assertIn('f"预览 {index}"', source)
        self.assertIn("caption=preview_captions", source)
        self.assertNotIn("caption=[path.name for path in previews]", source)


if __name__ == "__main__":
    unittest.main()
