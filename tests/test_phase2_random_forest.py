import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from phase1_complete_chain import ID_1, ID_2_EXCLUDED, ID_3
from phase2_random_forest import (
    CHECKPOINT_FEATURE_NAMES,
    DEFAULT_OUTPUT,
    FEATURE_NAMES,
    assign_owner_splits,
    make_checkpoint_features,
)


class Phase2RandomForestUnitTests(unittest.TestCase):
    def test_owner_split_is_disjoint_and_deterministic(self):
        owners = [f"owner_{index:03d}" for index in range(100)]
        first = assign_owner_splits(owners)
        second = assign_owner_splits(owners)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first["parent_track_id"].nunique(), len(owners))
        self.assertEqual(first.groupby("parent_track_id")["split"].nunique().max(), 1)
        counts = first["split"].value_counts().to_dict()
        self.assertEqual(counts, {"train": 70, "validation": 15, "test": 15})

    def test_checkpoint_features_reward_time_position_consistency(self):
        frame = pd.DataFrame(
            {
                "TIME": np.arange(0, 10_200, 200),
                "Tpointno": 1000 - np.arange(0, 51) * 5,
                "Speed": 25.0,
                "Wayno": 2,
                "Direct": 2,
            }
        )
        exact = make_checkpoint_features(
            frame, [{"time_ms": 4000, "mileage": 900, "lane": 2}]
        )
        wrong = make_checkpoint_features(
            frame, [{"time_ms": 9000, "mileage": 900, "lane": 4}]
        )
        self.assertEqual(exact[1], 0.0)
        self.assertEqual(exact[4], 0.0)
        self.assertLess(exact[2], wrong[2])
        self.assertLess(exact[5], wrong[5])

    def test_gps_is_not_a_model_feature(self):
        self.assertEqual(len(CHECKPOINT_FEATURE_NAMES), 6)
        self.assertFalse(any("gps" in name.lower() for name in FEATURE_NAMES))


class Phase2GeneratedArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        output = Path(DEFAULT_OUTPUT)
        cls.samples = pd.read_parquet(output / "random_cut_edge_samples.parquet")
        cls.assignments = pd.read_csv(
            output / "parent_track_split_assignments.csv", dtype=str
        )
        cls.report = json.loads(
            (output / "phase2_report.json").read_text(encoding="utf-8")
        )

    def test_generated_samples_have_no_parent_split_leakage(self):
        self.assertEqual(
            self.assignments.groupby("parent_track_id")["split"].nunique().max(), 1
        )
        self.assertFalse(
            self.assignments["parent_track_id"].isin({ID_1, ID_2_EXCLUDED, ID_3}).any()
        )
        for split in ("train", "validation", "test"):
            labels = set(self.samples.loc[self.samples["split"].eq(split), "label"])
            self.assertEqual(labels, {0, 1})

    def test_only_truth_edge_is_an_acceptance_gate(self):
        acceptance = self.report["acceptance"]
        self.assertEqual(acceptance["truth_edge"], [ID_1, ID_3])
        self.assertEqual(
            acceptance["id2_policy"], "diagnostic_only_not_an_acceptance_gate"
        )
        self.assertTrue(acceptance["passed"])
        self.assertTrue(all(acceptance["gates"].values()))
        self.assertFalse(any("2" in key for key in acceptance["gates"]))

    def test_quality_report_confirms_no_external_leakage(self):
        quality = self.report["quality_report"]
        self.assertEqual(quality["owner_split_overlap_count"], 0)
        self.assertEqual(quality["external_truth_id_leakage_count"], 0)
        self.assertEqual(quality["gps_feature_count"], 0)
        self.assertGreaterEqual(quality["selected_owner_count"], 200)


if __name__ == "__main__":
    unittest.main()
