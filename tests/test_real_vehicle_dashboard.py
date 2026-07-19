import unittest

from streamlit.testing.v1 import AppTest

import stitch_db_app as app


@unittest.skipUnless(
    app.REAL_VEHICLE_GPS.exists()
    and all(path.exists() for path in app.REAL_VALIDATION_FILES.values()),
    "真实跑车验证产物未提供",
)
class RealVehicleDashboardTests(unittest.TestCase):
    def test_real_vehicle_evidence_passes_gate(self):
        data = app.load_real_vehicle_validation()
        checks = app.real_vehicle_validation_checks(data)
        self.assertTrue(all(checks.values()), checks)
        self.assertEqual(len(data["report"]["approved_chain"]), 2)
        self.assertEqual(len(data["checkpoints"]), 4)

    def test_validation_figure_contains_all_evidence_layers(self):
        data = app.load_real_vehicle_validation()
        figure = app.real_vehicle_timeline_figure(data)
        names = {trace.name for trace in figure.data if trace.name}
        self.assertIn("GPS轨迹", names)
        self.assertIn("卡口抓拍时刻", names)
        self.assertIn("光栅预测过卡时刻", names)
        self.assertEqual(sum(name.startswith("光栅 ") for name in names), 2)

    def test_full_database_button_is_locked_by_default(self):
        page = AppTest.from_file("stitch_db_app.py", default_timeout=30).run()
        self.assertFalse(page.exception)
        run_button = next(
            button for button in page.button
            if button.label == "加载并拼接其他轨迹"
        )
        self.assertTrue(run_button.disabled)
        self.assertGreaterEqual(len(page.get("plotly_chart")), 1)
        self.assertGreaterEqual(len(page.dataframe), 1)


if __name__ == "__main__":
    unittest.main()
