"""由真实连续轨迹切割得到可追溯的拼接验证集。"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def evaluate_stitch_paths(
    paths: list[list[str]], owner_by_fragment: dict[str, str], all_fragment_ids: list[str]
) -> dict[str, float | int]:
    """按相邻边评估拼接，不用“整条链纯度”掩盖漏拼或错拼。"""
    predicted_edges = [(a, b) for path in paths for a, b in zip(path, path[1:])]
    true_edges: set[tuple[str, str]] = set()
    by_owner: dict[str, list[str]] = {}
    for fragment_id in all_fragment_ids:
        by_owner.setdefault(owner_by_fragment[fragment_id], []).append(fragment_id)
    for fragment_ids in by_owner.values():
        ordered = sorted(fragment_ids, key=lambda value: int(value.rsplit("_", 1)[-1]))
        true_edges.update(zip(ordered, ordered[1:]))
    predicted_set = set(predicted_edges)
    tp = len(predicted_set & true_edges)
    precision = tp / len(predicted_set) if predicted_set else 0.0
    recall = tp / len(true_edges) if true_edges else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    used = {fragment for path in paths for fragment in path}
    return {
        "true_edges": len(true_edges), "predicted_edges": len(predicted_set),
        "correct_edges": tp, "precision": precision, "recall": recall, "f1": f1,
        "fragment_coverage": len(used) / len(all_fragment_ids) if all_fragment_ids else 0.0,
    }


def fragment_to_dataframe(fragment: dict[str, Any]) -> pd.DataFrame:
    """将既有 ``fragments_slice.pkl`` 中的 NumPy 结构转为拼接引擎 DataFrame。"""
    return pd.DataFrame({
        "TIME": fragment["t"], "Tpointno": fragment["p"],
        "Speed": fragment["v"], "Wayno": fragment["w"],
        "Direct": fragment.get("d", np.zeros(len(fragment["t"]))),
    })


def build_cut_validation_set(
    source_path: str | Path, trajectory_count: int = 12, cuts_per_trajectory: int = 2,
    min_duration_seconds: float = 180.0, gap_range_seconds: tuple[float, float] = (5.0, 15.0),
    random_seed: int = 42,
) -> dict[str, Any]:
    """随机选择真值长轨迹，挖去盲区后返回碎片、真值及碎片归属关系。"""
    with Path(source_path).open("rb") as file:
        raw_fragments: dict[str, dict[str, Any]] = pickle.load(file)["fragments"]
    eligible: list[tuple[str, pd.DataFrame]] = []
    for trajectory_id, fragment in raw_fragments.items():
        frame = fragment_to_dataframe(fragment).sort_values("TIME").reset_index(drop=True)
        duration = (frame["TIME"].iloc[-1] - frame["TIME"].iloc[0]) / 1000.0 if len(frame) > 1 else 0.0
        if duration >= min_duration_seconds:
            eligible.append((str(trajectory_id), frame))
    if len(eligible) < trajectory_count:
        raise ValueError(f"可用真值长轨迹仅 {len(eligible)} 条，不足 {trajectory_count} 条")
    rng = np.random.default_rng(random_seed)
    selected_indices = rng.choice(len(eligible), size=trajectory_count, replace=False)
    min_gap, max_gap = gap_range_seconds
    pieces: dict[str, pd.DataFrame] = {}
    truth: dict[str, pd.DataFrame] = {}
    owner_by_piece: dict[str, str] = {}
    for selected_index in selected_indices:
        source_id, frame = eligible[int(selected_index)]
        time_s = frame["TIME"].to_numpy(dtype=float) / 1000.0
        valid_cuts = time_s[(time_s > time_s[0] + max_gap + 20) & (time_s < time_s[-1] - max_gap - 20)]
        if len(valid_cuts) < cuts_per_trajectory:
            continue
        cut_times = np.sort(rng.choice(valid_cuts, size=cuts_per_trajectory, replace=False))
        gaps = rng.uniform(min_gap, max_gap, size=cuts_per_trajectory)
        starts = np.r_[time_s[0] - 1, cut_times + gaps]
        ends = np.r_[cut_times, time_s[-1] + 1]
        truth[source_id] = frame
        for piece_index, (start, end) in enumerate(zip(starts, ends)):
            piece = frame[(time_s >= start) & (time_s < end)].copy()
            if len(piece) < 2:
                continue
            piece_id = f"{source_id}__part_{piece_index + 1}"
            pieces[piece_id] = piece
            owner_by_piece[piece_id] = source_id
    if not pieces:
        raise ValueError("切割后没有有效碎片")
    return {"fragments": pieces, "truth": truth, "owner_by_fragment": owner_by_piece}
