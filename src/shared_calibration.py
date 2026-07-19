"""两个 Streamlit 前端共用的确定性轨迹拼接校准。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.edge_scorer import fit_edge_probability_scorer
from src.stitch_validation import build_cut_validation_set, evaluate_stitch_paths
from src.trajectory_stitching import StitchingConfig, find_global_stitch_paths


@dataclass(frozen=True)
class SharedCalibrationConfig:
    trajectory_count: int = 20
    cuts_per_trajectory: int = 2
    random_seed: int = 42
    gap_min_seconds: float = 5.0
    gap_max_seconds: float = 15.0
    # 与数据库推理保持同一候选分布，避免只见过5-30秒却外推到600秒。
    max_gap_seconds: float = 600.0
    max_gap_distance_m: float = 5_000.0
    allowed_lane_delta: int = 2
    candidate_policy: str = "relaxed"
    max_time_overlap_seconds: float = 0.5
    relaxed_hard_min_speed_kmh: float = 0.0


DEFAULT_SHARED_CALIBRATION = SharedCalibrationConfig()


def run_shared_calibration(
    source_path: str | Path,
    settings: SharedCalibrationConfig = DEFAULT_SHARED_CALIBRATION,
) -> dict[str, Any]:
    """确定性构造同一验证集、模型、阈值和验证结果。"""
    dataset = build_cut_validation_set(
        source_path,
        trajectory_count=settings.trajectory_count,
        cuts_per_trajectory=settings.cuts_per_trajectory,
        gap_range_seconds=(settings.gap_min_seconds, settings.gap_max_seconds),
        random_seed=settings.random_seed,
    )
    config = StitchingConfig(
        max_gap_seconds=settings.max_gap_seconds,
        max_gap_distance_m=settings.max_gap_distance_m,
        allowed_lane_delta=settings.allowed_lane_delta,
        candidate_policy=settings.candidate_policy,
        max_time_overlap_seconds=settings.max_time_overlap_seconds,
        relaxed_hard_min_speed_kmh=settings.relaxed_hard_min_speed_kmh,
    )
    scorer, threshold, report = fit_edge_probability_scorer(
        dataset["fragments"], dataset["owner_by_fragment"],
        config=config, random_seed=settings.random_seed,
    )
    paths = find_global_stitch_paths(
        dataset["fragments"], threshold, config,
        edge_score=scorer.score, include_singletons=True,
    )
    metrics = evaluate_stitch_paths(
        paths, dataset["owner_by_fragment"], list(dataset["fragments"]),
    )
    return {
        "settings": settings, "dataset": dataset, "config": config,
        "scorer": scorer, "threshold": threshold, "report": report,
        "paths": paths, "metrics": metrics,
    }
