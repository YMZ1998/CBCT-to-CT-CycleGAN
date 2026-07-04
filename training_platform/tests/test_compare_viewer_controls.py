import unittest
from pathlib import Path


COMPARE_PAGE = Path(__file__).resolve().parents[1] / "pages" / "05_Compare.py"


class CompareViewerControlsTests(unittest.TestCase):
    def test_viewer_exposes_fast_slice_navigation(self):
        source = COMPARE_PAGE.read_text(encoding="utf-8")

        for token in (
            'id="first"',
            'id="last"',
            'id="sliceStep"',
            'event.key === "Home"',
            'event.key === "End"',
            'event.key === "PageDown"',
            'event.key === "PageUp"',
        ):
            self.assertIn(token, source)

    def test_viewer_exposes_synced_crosshair_overlay(self):
        source = COMPARE_PAGE.read_text(encoding="utf-8")

        for token in (
            "cursorPoint: null",
            "function drawCrosshair",
            "state.cursorPoint = point",
            "drawCrosshair(ctx, panel, drawBoxes[panel])",
            'canvas.addEventListener("pointerleave"',
        ):
            self.assertIn(token, source)

    def test_viewer_draws_measurement_labels_on_canvas(self):
        source = COMPARE_PAGE.read_text(encoding="utf-8")

        for token in (
            "function measurementLabel",
            "function drawMeasurementLabel",
            "drawMeasurementLabel(ctx, label",
            "measure.label = label",
            "document.getElementById(\"measureStatus\").textContent = status",
        ):
            self.assertIn(token, source)

    def test_viewer_can_undo_last_measurement(self):
        source = COMPARE_PAGE.read_text(encoding="utf-8")

        for token in (
            'id="undoMeasure"',
            "function undoMeasurement",
            "state.measurements.pop()",
            'document.getElementById("undoMeasure").addEventListener("click", undoMeasurement)',
            'event.key === "Backspace"',
            'event.key === "Delete"',
        ):
            self.assertIn(token, source)

    def test_roi_canvas_label_includes_mean_delta_hu(self):
        source = COMPARE_PAGE.read_text(encoding="utf-8")

        for token in (
            "function roiSummary",
            "meanDelta",
            "`ROI ${summary.cols}x${summary.rows} | Δ ${fmt(summary.meanDelta)} HU`",
            "summary.cbctMean",
            "summary.ctMean",
        ):
            self.assertIn(token, source)

    def test_viewer_ignores_tiny_measurements(self):
        source = COMPARE_PAGE.read_text(encoding="utf-8")

        for token in (
            "function isMeaningfulMeasure",
            "lineLengthMm(measure) > 0",
            "summary.cols * summary.rows > 1",
            "if (!isMeaningfulMeasure(measure))",
        ):
            self.assertIn(token, source)

    def test_heatmap_uses_clinical_dark_to_hot_palette(self):
        source = COMPARE_PAGE.read_text(encoding="utf-8")

        for token in (
            "const heatStops =",
            "[0.0, [2, 8, 23]]",
            "function interpolateHeatColor",
            "return interpolateHeatColor(heatStops",
            "heatColor(0)",
        ):
            self.assertIn(token, source)

    def test_heatmap_masks_air_background(self):
        source = COMPARE_PAGE.read_text(encoding="utf-8")

        for token in (
            "function isAirBackground",
            "cbctHu <= -950 && ctHu <= -750",
            "kind === \"heat\" && isAirBackground(cbctHu, ctHu)",
            "heatColor(0)",
        ):
            self.assertIn(token, source)

    def test_viewer_has_full_demo_reset_action(self):
        source = COMPARE_PAGE.read_text(encoding="utf-8")

        for token in (
            'id="resetViewer"',
            "function resetViewerState",
            "state.slice = initialSlice",
            "state.wl = payload.window.wl",
            "state.ww = payload.window.ww",
            "state.heatMax = payload.heatMaxHu",
            "state.measurements = []",
            'setTool("pan")',
            'document.getElementById("resetViewer").addEventListener("click", resetViewerState)',
            'event.key.toLowerCase() === "d"',
        ):
            self.assertIn(token, source)

    def test_viewer_exposes_orientation_controls(self):
        source = COMPARE_PAGE.read_text(encoding="utf-8")

        for token in (
            'id="flipH"',
            'id="flipV"',
            'id="rotateView"',
            "flipH: false",
            "flipV: false",
            "rotation: 0",
            "function applyOrientationTransform",
            "state.flipH = !state.flipH",
            "state.flipV = !state.flipV",
            "state.rotation = (state.rotation + 90) % 360",
            'event.key.toLowerCase() === "h"',
            'event.key.toLowerCase() === "v"',
            'event.key.toLowerCase() === "o"',
        ):
            self.assertIn(token, source)

    def test_viewer_caches_panel_pixels_between_view_transforms(self):
        source = COMPARE_PAGE.read_text(encoding="utf-8")

        for token in (
            "const imageCache =",
            "function imageCacheKey",
            "function ensurePanelImage",
            "cached.key !== key",
            "offscreenContexts[panel].putImageData(makeImageData(kind), 0, 0)",
            "ensurePanelImage(panel, kind)",
        ):
            self.assertIn(token, source)
        self.assertNotIn("const image = makeImageData(kind);", source)

    def test_compare_detail_strip_hides_source_filenames(self):
        source = COMPARE_PAGE.read_text(encoding="utf-8")

        self.assertNotIn('("CBCT", DEMO_CBCT_PATH.name)', source)
        self.assertNotIn('("CT", DEMO_CT_PATH.name)', source)
        self.assertIn('("输入序列", "CBCT")', source)
        self.assertIn('("输出序列", "CT")', source)


if __name__ == "__main__":
    unittest.main()
