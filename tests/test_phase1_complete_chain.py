import unittest

from phase1_complete_chain import (
    ID_1,
    ID_2_EXCLUDED,
    ID_3,
    build_checkpoint_comparison,
    build_reconstructed_chains,
)
from phase1_real_vehicle_audit import run_audit


class CompleteChainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = run_audit(write_outputs=False)
        cls.baseline, cls.anchored, cls.diagnostics = build_reconstructed_chains(cls.audit)
        cls.comparison = build_checkpoint_comparison(
            cls.audit, cls.baseline, cls.anchored
        )

    def test_chain_uses_only_first_and_third_observed_ids(self):
        observed_ids = set(
            self.anchored.loc[
                self.anchored["point_source"].eq("observed_raster"), "track_id"
            ].astype(str)
        )
        self.assertEqual(observed_ids, {ID_1, ID_3})
        self.assertNotIn(ID_2_EXCLUDED, observed_ids)

    def test_gap_is_physically_plausible_and_monotonic(self):
        self.assertAlmostEqual(self.diagnostics["gap_seconds"], 60.4)
        self.assertAlmostEqual(self.diagnostics["gap_distance_m"], 1420.0)
        self.assertGreater(self.diagnostics["baseline_speed_kmh"], 60.0)
        self.assertLess(self.diagnostics["baseline_speed_kmh"], 120.0)
        self.assertTrue(self.anchored["TIME"].is_monotonic_increasing)
        self.assertTrue((self.anchored["TIME"].diff().dropna() > 0).all())
        self.assertTrue((self.anchored["Tpointno"].diff().dropna() <= 0).all())

    def test_KKJK24_is_explicit_anchor_not_validation(self):
        row = self.comparison.loc[
            self.comparison["method"].eq("KKJK-24约束插值")
            & self.comparison["gantry_key"].eq("KKJK-24")
        ].iloc[0]
        self.assertEqual(row["predicted_point_source"], "checkpoint_anchor")
        self.assertEqual(
            row["evidence_role"],
            "construction_anchor_not_independent_validation",
        )
        self.assertAlmostEqual(float(row["time_error_s"]), 0.0)

    def test_endpoint_baseline_does_not_leak_KKJK24_anchor(self):
        row = self.comparison.loc[
            self.comparison["method"].eq("端点线性基线")
            & self.comparison["gantry_key"].eq("KKJK-24")
        ].iloc[0]
        self.assertEqual(row["predicted_point_source"], "interpolated")
        self.assertAlmostEqual(float(row["time_error_s"]), -7.187, places=3)
        self.assertEqual(row["evidence_role"], "independent_comparison")

    def test_independent_checkpoints_remain_observed(self):
        independent = self.comparison.loc[
            self.comparison["method"].eq("KKJK-24约束插值")
            & self.comparison["gantry_key"].isin(["KKJK-27", "KKJK-23", "KKJK-21"])
        ]
        self.assertTrue(independent["predicted_point_source"].eq("observed_raster").all())
        self.assertTrue(independent["evidence_role"].eq("independent_comparison").all())


if __name__ == "__main__":
    unittest.main()
