import unittest

import pandas as pd

from src.edge_scorer import fit_confirmed_edge_anchor_scorer
from src.ground_truth_validation import (
    RealVehicleTruth,
    evaluate_real_vehicle,
    interpolate_chain,
    validate_checkpoint_correspondence,
    validate_gps_alignment,
)
from src.trajectory_stitching import (
    StitchingConfig,
    extract_fragment_profile,
    filter_candidates_by_spatiotemporal,
    find_global_stitch_paths,
)


def trajectory(start_s, end_s, start_m, speed_mps=10.0, lane=1, direction=2):
    seconds = list(range(start_s, end_s + 1))
    return pd.DataFrame({
        "TIME": [second * 1000 for second in seconds],
        "Speed": [speed_mps] * len(seconds),
        "Tpointno": [start_m + (second - start_s) * speed_mps for second in seconds],
        "Wayno": [lane] * len(seconds),
        "Direct": [direction] * len(seconds),
    })


class CandidateAndRejectionTests(unittest.TestCase):
    def test_confirmed_edge_anchor_learns_features_without_forcing_ids(self):
        trajectories = {
            "a": trajectory(0, 10, 0, speed_mps=10),
            "b": trajectory(12, 20, 120, speed_mps=10),
            "c": trajectory(12, 20, 150, speed_mps=15),
            "x": trajectory(0, 10, 20, speed_mps=8),
        }

        class ConstantBaseScorer:
            confidence = 0.0
            blend_weight = 0.0

            @staticmethod
            def score(source, target, candidate):
                return 0.5

        config = StitchingConfig(
            candidate_policy="relaxed", max_gap_seconds=30,
            relaxed_hard_min_speed_kmh=0,
            relaxed_hard_max_speed_kmh=5000,
        )
        scorer, report = fit_confirmed_edge_anchor_scorer(
            ConstantBaseScorer(), trajectories, [("a", "b")], config,
            anchor_weight=1.0,
        )
        self.assertTrue(report["enabled"])
        self.assertEqual(report["positive_examples"], 1)
        self.assertGreater(report["negative_examples"], 0)
        self.assertEqual(report["terminal_sources"], ["b"])

        source = extract_fragment_profile(trajectories["a"], config)
        profiles = {
            key: extract_fragment_profile(value, config)
            for key, value in trajectories.items()
        }
        candidates = {
            item.trajectory_id: item
            for item in filter_candidates_by_spatiotemporal(source, profiles, config)
        }
        correct = scorer.score(source, profiles["b"], candidates["b"])
        alternative = scorer.score(source, profiles["c"], candidates["c"])
        self.assertGreater(correct, alternative)
        if report["recommended_threshold"] is not None:
            self.assertGreater(correct, report["recommended_threshold"])
            self.assertGreater(
                report["recommended_threshold"],
                report["maximum_terminal_negative_score"],
            )

    def test_relaxed_policy_does_not_hard_reject_lane_delta(self):
        trajectories = {
            "a": trajectory(0, 10, 0, lane=1),
            "b": trajectory(12, 20, 120, lane=4),
        }
        paths = find_global_stitch_paths(
            trajectories, 0.5,
            StitchingConfig(
                candidate_policy="relaxed", max_gap_seconds=30,
                relaxed_hard_max_speed_kmh=240, allowed_lane_delta=0,
            ),
            edge_score=lambda source, target, candidate: 1.0,
            include_singletons=True,
        )
        self.assertIn(["a", "b"], paths)

    def test_relaxed_policy_tolerates_subsecond_detector_overlap(self):
        a = trajectory(0, 10, 0)
        b = trajectory(10, 18, 203)
        b["TIME"] = b["TIME"] - 200
        paths, diagnostics = find_global_stitch_paths(
            {"a": a, "b": b}, 0.5,
            StitchingConfig(
                candidate_policy="relaxed", max_gap_seconds=30,
                max_time_overlap_seconds=0.5, short_gap_uncertainty_seconds=1.0,
            ),
            edge_score=lambda source, target, candidate: 1.0,
            include_singletons=True, return_diagnostics=True,
        )
        self.assertIn(["a", "b"], paths)
        edge = diagnostics["edge_rows"][0]
        self.assertGreater(edge["gap_speed_kmh"], 0)
        self.assertLess(edge["gap_speed_kmh"], 240)

    def test_relaxed_policy_rejects_long_gap_with_implausibly_low_speed(self):
        trajectories = {
            "a": trajectory(0, 10, 0),
            "b": trajectory(110, 120, 101),
        }
        paths, diagnostics = find_global_stitch_paths(
            trajectories, 0.5,
            StitchingConfig(
                candidate_policy="relaxed", max_gap_seconds=600,
                relaxed_hard_min_speed_kmh=20,
            ),
            edge_score=lambda source, target, candidate: 1.0,
            include_singletons=True, return_diagnostics=True,
        )
        self.assertTrue(all(len(path) == 1 for path in paths))
        self.assertEqual(
            diagnostics["candidate_reason_counts"]["physical_speed_floor"], 1,
        )

    def test_ambiguous_top_score_is_rejected(self):
        trajectories = {
            "a": trajectory(0, 10, 0),
            "b": trajectory(12, 20, 120),
            "c": trajectory(12, 20, 122),
        }
        paths, diagnostics = find_global_stitch_paths(
            trajectories, 0.5,
            StitchingConfig(
                candidate_policy="relaxed", max_gap_seconds=30,
                min_similarity_margin=0.05, max_successors_per_node=1,
            ),
            edge_score=lambda source, target, candidate: 0.90 if source.length_m < 105 else 0.0,
            include_singletons=True, return_diagnostics=True,
        )
        self.assertTrue(all(len(path) == 1 for path in paths))
        a_rows = [row for row in diagnostics["edge_rows"] if row["source"] == "a"]
        self.assertEqual(a_rows[0]["reject_reason"], "ambiguous_top_margin")

    def test_rejected_incoming_edge_cannot_veto_source_qualified_edge(self):
        trajectories = {
            "a": trajectory(0, 10, 0),
            "x": trajectory(0, 10, 1000),
            "t": trajectory(12, 20, 120),
            "y": trajectory(12, 20, 1120),
        }

        def score(source, target, candidate):
            source_high = source.head.start_position_m > 500
            target_high = target.head.start_position_m > 500
            return {
                (False, False): 0.90, (False, True): 0.70,
                (True, False): 0.95, (True, True): 1.00,
            }[(source_high, target_high)]

        paths, diagnostics = find_global_stitch_paths(
            trajectories, 0.5,
            StitchingConfig(
                candidate_policy="relaxed", max_gap_seconds=30,
                relaxed_hard_min_speed_kmh=0,
                relaxed_hard_max_speed_kmh=5000,
                min_similarity_margin=0.05,
                max_successors_per_node=1, require_mutual_best=True,
            ),
            edge_score=score, include_singletons=True, return_diagnostics=True,
        )
        self.assertIn(["a", "t"], paths)
        x_to_t = next(
            row for row in diagnostics["edge_rows"]
            if row["source"] == "x" and row["target"] == "t"
        )
        self.assertEqual(x_to_t["reject_reason"], "not_source_top_k")

    def test_only_human_plate_conflicts_are_hard_rejected(self):
        a = trajectory(0, 10, 0)
        b = trajectory(12, 20, 120)
        a.attrs["checkpoint_events"] = [{"plate": "A", "source": "confirmed"}]
        b.attrs["checkpoint_events"] = [{"plate": "B", "source": "automatic_label"}]
        paths = find_global_stitch_paths(
            {"a": a, "b": b}, 0.5,
            StitchingConfig(candidate_policy="relaxed", max_gap_seconds=30),
            edge_score=lambda source, target, candidate: 1.0,
            include_singletons=True,
        )
        self.assertIn(["a", "b"], paths)


class RealVehicleValidationTests(unittest.TestCase):
    def test_interpolation_has_provenance_and_gps_metrics(self):
        trajectories = {
            "a": trajectory(0, 2, 0),
            "b": trajectory(4, 6, 40),
        }
        complete, issues = interpolate_chain(["a", "b"], trajectories, step_ms=500)
        self.assertFalse(issues)
        self.assertIn("interpolated", set(complete["point_source"]))
        gps = pd.DataFrame({"TIME": [1000, 3000, 5000], "GPS_MILEAGE": [10.0, 30.0, 50.0]})
        metrics = validate_gps_alignment(complete, gps)
        self.assertEqual(metrics["status"], "ok")
        self.assertAlmostEqual(metrics["mae_m"], 0.0)

    def test_checkpoint_conflict_requires_human_evidence(self):
        track = trajectory(0, 5, 0)
        track.attrs["checkpoint_events"] = [{
            "label": "K1", "mileage": 20.0, "time_ms": 2000,
            "plate": "OTHER", "validation_level": "human_confirmed",
        }]
        complete, _ = interpolate_chain(["a"], {"a": track})
        table = validate_checkpoint_correspondence(complete, {"a": track}, ["a"], expected_plate="SPORT")
        self.assertEqual(table.iloc[0]["match_status"], "plate_conflict")

    def test_real_vehicle_metrics_report_missing_and_foreign_ids(self):
        truth = RealVehicleTruth(("a", "b", "c"), "SPORT", 2)
        diagnostics = {"edge_rows": [{
            "source": "a", "target": "b", "similarity": 0.9,
            "source_rank": 1, "accepted": True, "reject_reason": "accepted",
        }]}
        result = evaluate_real_vehicle([["a", "b", "x"], ["c"]], truth, diagnostics)
        self.assertEqual(result["missing_track_ids"], ["c"])
        self.assertEqual(result["foreign_track_ids"], ["x"])
        self.assertFalse(result["exact_chain_match"])


if __name__ == "__main__":
    unittest.main()
