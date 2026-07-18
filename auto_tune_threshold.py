"""从连续真值轨迹挖空生成正样本，自动标定拼接相似度阈值。"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from src.trajectory_stitching import StitchingConfig, TrajectorySchemaError, calculate_similarity, extract_kinematic_features


def auto_tune_similarity_threshold(
    trajectories: Mapping[str, pd.DataFrame], config: StitchingConfig = StitchingConfig(),
    min_duration_seconds: float = 180.0, samples_per_trajectory: int = 3,
    gap_seconds_range: tuple[float, float] = (5.0, 15.0), random_seed: int = 42,
) -> tuple[float, pd.DataFrame]:
    """返回保证约 95% 正样本通过的下分位相似度阈值及样本明细。"""
    rng = np.random.default_rng(random_seed)
    scores: list[dict[str, float | str]] = []
    min_gap, max_gap = gap_seconds_range
    if min_gap <= 0 or max_gap < min_gap:
        raise ValueError("gap_seconds_range 必须满足 0 < min <= max")
    for trajectory_id, trajectory in trajectories.items():
        try:
            ordered = trajectory.sort_values("TIME").reset_index(drop=True)
            time_s = pd.to_numeric(ordered["TIME"], errors="coerce").to_numpy(float) / 1000.0
            if len(time_s) < 4 or time_s[-1] - time_s[0] < min_duration_seconds:
                continue
            for _ in range(samples_per_trajectory):
                cut_time = float(rng.uniform(time_s[0] + max_gap, time_s[-1] - max_gap))
                gap_s = float(rng.uniform(min_gap, max_gap))
                left = ordered[time_s < cut_time]
                right = ordered[time_s >= cut_time + gap_s]
                if len(left) < 2 or len(right) < 2:
                    continue
                score = calculate_similarity(extract_kinematic_features(left, config), right, config)
                scores.append({"trajectory_id": str(trajectory_id), "gap_seconds": gap_s, "similarity": score})
        except (KeyError, TrajectorySchemaError):
            continue
    details = pd.DataFrame(scores)
    if details.empty:
        raise ValueError("没有生成有效正样本：请检查轨迹时长、字段或采样频率")
    # score 越高越相似；取 5% 分位，使约 95% 真值正样本 >= 此阈值。
    return float(details["similarity"].quantile(0.05)), details


def main() -> None:
    parser = argparse.ArgumentParser(description="使用连续长轨迹自动标定相似度阈值")
    parser.add_argument("--input", type=Path, required=True, help="pickle 文件，内容为 {id: DataFrame}")
    parser.add_argument("--output", type=Path, default=Path("artifacts/positive_pair_scores.csv"))
    args = parser.parse_args()
    with args.input.open("rb") as file:
        trajectories = pickle.load(file)
    threshold, details = auto_tune_similarity_threshold(trajectories)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    details.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"similarity_threshold={threshold:.4f}; positive_pairs={len(details)}; output={args.output}")


if __name__ == "__main__":
    main()
