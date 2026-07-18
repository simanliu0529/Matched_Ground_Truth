import pandas as pd

from src.stitch_validation import evaluate_stitch_paths
from src.trajectory_stitching import StitchingConfig, find_global_stitch_paths


def _trajectory(start_s: int, end_s: int, start_m: float, speed_mps: float = 10.0):
    seconds = list(range(start_s, end_s + 1))
    return pd.DataFrame({
        "TIME": [value * 1000 for value in seconds],
        "Speed": [speed_mps] * len(seconds),
        "Tpointno": [start_m + (value - start_s) * speed_mps for value in seconds],
        "Wayno": [1] * len(seconds),
        "Direct": [2] * len(seconds),
    })


def test_global_paths_keep_single_trajectory_and_form_long_chain():
    trajectories = {
        "a": _trajectory(0, 10, 0),
        "b": _trajectory(12, 20, 120),
        "c": _trajectory(0, 20, 2000),
    }
    config = StitchingConfig(max_gap_seconds=5, max_gap_distance_m=100)
    paths = find_global_stitch_paths(
        trajectories, 0.5, config,
        edge_score=lambda source, target, candidate: 1.0,
        include_singletons=True,
    )
    assert ["a", "b"] in paths
    assert ["c"] in paths
    assert sorted(item for path in paths for item in path) == ["a", "b", "c"]


def test_validation_reports_edge_precision_recall_and_coverage():
    owners = {
        "x__part_1": "x", "x__part_2": "x", "x__part_3": "x",
        "y__part_1": "y", "y__part_2": "y",
    }
    paths = [["x__part_1", "x__part_2", "y__part_1"], ["x__part_3"]]
    result = evaluate_stitch_paths(paths, owners, list(owners))
    assert result["true_edges"] == 3
    assert result["predicted_edges"] == 2
    assert result["correct_edges"] == 1
    assert result["precision"] == 0.5
    assert result["recall"] == 1 / 3
    assert result["fragment_coverage"] == 0.8


def test_time_index_keeps_same_candidate_result():
    trajectories = {
        "a": _trajectory(0, 10, 0),
        "b": _trajectory(12, 20, 120),
        "c": _trajectory(100, 110, 1000),
    }
    paths = find_global_stitch_paths(
        trajectories, 0.5,
        StitchingConfig(max_gap_seconds=5, max_gap_distance_m=100),
        edge_score=lambda source, target, candidate: 1.0,
        include_singletons=True,
    )
    assert ["a", "b"] in paths
    assert ["c"] in paths
