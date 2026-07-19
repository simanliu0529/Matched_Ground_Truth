from __future__ import annotations

import unittest

import pandas as pd

from phase1_real_vehicle_audit import (
    build_checkpoint_correspondence,
    build_overlap_summary,
    capture_position,
    load_truth,
)


def _track(times, positions):
    return pd.DataFrame(
        {
            "TIME": times,
            "Tpointno": positions,
            "Speed": [20.0] * len(times),
            "Wayno": [2] * len(times),
            "Direct": [2] * len(times),
        }
    )


class Phase1RealVehicleAuditTests(unittest.TestCase):
    def test_capture_position_prefers_cross_center(self):
        position, source = capture_position(
            gantry_mileage=1_121_695,
            direction=2,
            offset_m=22,
            cross_lo=1_121_710,
            cross_hi=1_121_725,
        )
        self.assertEqual(position, 1_121_717.5)
        self.assertEqual(source, "gantry_meta.cross_center")

    def test_direction_two_offset_is_before_gantry_in_motion_direction(self):
        position, source = capture_position(
            gantry_mileage=1_121_695,
            direction=2,
            offset_m=22,
        )
        self.assertEqual(position, 1_121_717)
        self.assertEqual(source, "directional_offset")

    def test_overlap_summary_reports_containment_and_short_overlap(self):
        trajectories = {
            "a": _track([1_000, 2_000, 3_000], [30, 20, 10]),
            "b": _track([500, 1_000, 2_000, 3_000, 4_000], [35, 30, 20, 10, 0]),
            "c": _track([3_500, 4_000, 5_000], [5, 0, -10]),
        }
        result = build_overlap_summary(trajectories, ["a", "b", "c"])
        self.assertEqual(result["overlap_seconds"].tolist(), [2.0, 0.5])
        self.assertEqual(result["synchronized_point_count"].tolist(), [3, 1])
        self.assertEqual(result["overlap_mileage_mae_m"].tolist(), [0.0, 0.0])

    def test_truth_file_has_three_unique_ids_in_capture_order(self):
        truth = load_truth("real_vehicle_truth_0711.json")
        self.assertEqual(truth["source"], "human_visual")
        self.assertEqual(len(truth["ordered_track_ids"]), 3)
        self.assertEqual(len(set(truth["ordered_track_ids"])), 3)
        self.assertEqual(len(truth["captures"]), 4)

    def test_checkpoint_table_exposes_raster_gps_time_difference(self):
        truth = {
            "direction": 2,
            "timezone": "Asia/Shanghai",
            "checkpoint_capture_offset_m": 22,
            "captures": [
                {
                    "capture_time": "2026-07-10 12:00:00.000",
                    "gantry_key": "K1",
                    "lane": 2,
                    "track_id": "a",
                }
            ],
        }
        capture_ms = 1783656000000
        trajectories = {
            "a": _track(
                [capture_ms, capture_ms + 2_000],
                [1_022, 1_000],
            )
        }
        gps = pd.DataFrame(
            {
                "timestamp_ms": [capture_ms, capture_ms + 1_000],
                "mileage": [1_022, 1_000],
            }
        )
        meta = {
            "K1": {
                "gantry_mileage": 978,
                "cross_lo": 995,
                "cross_hi": 1_005,
            }
        }
        result = build_checkpoint_correspondence(truth, trajectories, gps, meta)
        self.assertEqual(result.loc[0, "track_time_error_s"], 2.0)
        self.assertEqual(result.loc[0, "gps_time_error_s"], 1.0)
        self.assertEqual(result.loc[0, "raster_gps_time_difference_s"], 1.0)


if __name__ == "__main__":
    unittest.main()
