import unittest

import pandas as pd

from phase1_complete_chain import ID_1, ID_2_EXCLUDED, ID_3
from phase1_real_vehicle_audit import run_audit
from phase2_random_forest import DEFAULT_OUTPUT
from src.random_forest_stitch_scorer import (
    build_random_forest_stitch_scorer,
    normalize_probability,
)
from src.trajectory_stitching import (
    StitchingConfig,
    extract_fragment_profile,
    filter_candidates_by_spatiotemporal,
    find_global_stitch_paths,
)


def synthetic_trajectory(start_ms, end_ms, start_mileage, speed_mps=20.0):
    times = list(range(start_ms, end_ms + 1, 200))
    return pd.DataFrame(
        {
            "TIME": times,
            "Speed": speed_mps,
            "Tpointno": [
                start_mileage - speed_mps * ((time_ms - start_ms) / 1000.0)
                for time_ms in times
            ],
            "Wayno": 2,
            "Direct": 2,
        }
    )


class RandomForestStitchIntegrationTests(unittest.TestCase):
    def test_probability_normalization_maps_own_threshold_to_half(self):
        self.assertAlmostEqual(normalize_probability(0.25, 0.25), 0.5)
        self.assertLess(normalize_probability(0.10, 0.25), 0.5)
        self.assertGreater(normalize_probability(0.75, 0.25), 0.5)

    def test_without_checkpoint_evidence_uses_raster_fallback(self):
        trajectories = {
            "a": synthetic_trajectory(0, 10_000, 1000),
            "b": synthetic_trajectory(12_000, 22_000, 760),
        }
        config = StitchingConfig(
            max_gap_seconds=30,
            max_gap_distance_m=1000,
            candidate_policy="relaxed",
        )
        scorer, _, metadata = build_random_forest_stitch_scorer(
            trajectories, config, model_dir=DEFAULT_OUTPUT
        )
        profiles = {
            key: extract_fragment_profile(value, config)
            for key, value in trajectories.items()
        }
        candidate = filter_candidates_by_spatiotemporal(
            profiles["a"], [("b", profiles["b"])], config
        )[0]
        score = scorer.score(profiles["a"], profiles["b"], candidate)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
        audit = scorer.audit_frame().iloc[0]
        self.assertEqual(audit["rf_mode"], "raster_only_fallback")
        self.assertEqual(metadata["checkpoint_source_count"], 0)

    def test_truth_database_selects_first_to_third_with_checkpoint_model(self):
        audit = run_audit(write_outputs=False)
        config = StitchingConfig(
            max_gap_seconds=120,
            max_gap_distance_m=5000,
            candidate_policy="relaxed",
            max_time_overlap_seconds=0.5,
            min_similarity_margin=0.02,
            require_mutual_best=True,
            max_successors_per_node=1,
        )
        scorer, _, metadata = build_random_forest_stitch_scorer(
            audit.trajectories,
            config,
            model_dir=DEFAULT_OUTPUT,
            checkpoint_evidence_path=(
                DEFAULT_OUTPUT / "random_forest_checkpoint_evidence_0711.json"
            ),
        )
        paths = find_global_stitch_paths(
            audit.trajectories,
            0.5,
            config,
            edge_score=scorer.score,
            include_singletons=True,
        )
        self.assertIn([ID_1, ID_3], paths)
        self.assertIn([ID_2_EXCLUDED], paths)
        self.assertEqual(metadata["checkpoint_source_count"], 1)
        edge = scorer.audit_frame().iloc[0]
        self.assertEqual(edge["rf_mode"], "checkpoint_aware")
        self.assertGreater(float(edge["normalized_score"]), 0.5)


if __name__ == "__main__":
    unittest.main()
