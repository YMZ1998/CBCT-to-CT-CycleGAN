import unittest
from pathlib import Path


MONITOR_PAGE = Path(__file__).resolve().parents[1] / "pages" / "03_Monitor.py"


class MonitorPageTests(unittest.TestCase):
    def test_monitor_uses_business_task_rows_by_default(self):
        source = MONITOR_PAGE.read_text(encoding="utf-8")

        self.assertIn("run_row", source)
        self.assertIn("task_titles =", source)
        self.assertIn('"train": "模型训练"', source)
        self.assertIn('"preprocess": "数据准备"', source)
        self.assertIn('"onnx": "模型导出"', source)
        self.assertIn("task_label", source)
        self.assertIn("st.expander(\"运行诊断\")", source)
        self.assertIn('f"{kind} · {created} · {finished}"', source)
        self.assertNotIn("任务类型 {kind}", source)
        self.assertNotIn("创建时间 {created}", source)
        self.assertNotIn("结束时间 {finished}", source)
        self.assertNotIn("st.dataframe(pd.DataFrame(job_rows)", source)
        self.assertNotIn('"child_pid": job.get("child_pid")', source)

    def test_monitor_hides_gpu_table_behind_diagnostics(self):
        source = MONITOR_PAGE.read_text(encoding="utf-8")

        self.assertIn('section_header("资源状态")', source)
        self.assertIn('st.expander("硬件诊断")', source)
        self.assertIn("gpu_available", source)
        self.assertNotIn('with col2:', source)


if __name__ == "__main__":
    unittest.main()
