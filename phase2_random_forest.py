"""第二阶段至验收：随机切割、自监督边样本、随机森林与敏感性分析。

数据库只读；鄂AFQ6518 的 #1/#2/#3 全部从训练、验证、测试划分中排除。
独立验收只对 #1→#3 设置硬门槛，涉及 #2 的边仅作诊断展示。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from phase1_real_vehicle_audit import DEFAULT_DB, _connect_read_only, run_audit
from phase1_complete_chain import ID_1, ID_2_EXCLUDED, ID_3
from src.edge_scorer import EDGE_FEATURE_NAMES, make_edge_features
from src.trajectory_stitching import Candidate, FragmentProfile, StitchingConfig, extract_fragment_profile


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "artifacts" / "0711_tree_stitching" / "random_forest"
EXTERNAL_IDS = {ID_1, ID_2_EXCLUDED, ID_3}
RANDOM_SEED = 42

EXTRA_FEATURE_NAMES = (
    "gap_time_s_raw",
    "gap_distance_m_raw",
    "implied_speed_kmh_raw",
    "source_end_speed_kmh_raw",
    "target_start_speed_kmh_raw",
    "endpoint_speed_delta_kmh_raw",
    "implied_endpoint_speed_delta_kmh",
    "lane_delta_raw",
    "time_overlap_s_raw",
    "direction_consistency_raw",
    "source_duration_s_raw",
    "target_duration_s_raw",
    "directional_position_residual_m",
    "directional_position_residual_norm",
)
CHECKPOINT_FEATURE_NAMES = (
    "checkpoint_observation_count",
    "checkpoint_abs_time_error_min_s",
    "checkpoint_abs_time_error_median_s",
    "checkpoint_abs_time_error_max_s",
    "checkpoint_abs_mileage_error_at_capture_median_m",
    "checkpoint_lane_delta_median",
)
FEATURE_NAMES = tuple(EDGE_FEATURE_NAMES) + EXTRA_FEATURE_NAMES + CHECKPOINT_FEATURE_NAMES


@dataclass(frozen=True)
class Phase2Bundle:
    model: RandomForestClassifier
    threshold: float
    samples: pd.DataFrame
    split_assignments: pd.DataFrame
    metrics: pd.DataFrame
    hyperparameter_sensitivity: pd.DataFrame
    threshold_sensitivity: pd.DataFrame
    feature_importance: pd.DataFrame
    ablation: pd.DataFrame
    response_curves: pd.DataFrame
    external_candidates: pd.DataFrame
    external_diagnostics: pd.DataFrame
    acceptance: dict[str, Any]
    quality_report: dict[str, Any]
    figure: go.Figure


def _load_track_summaries(db_path: str | Path) -> pd.DataFrame:
    with _connect_read_only(db_path) as con:
        return pd.read_sql_query(
            "SELECT track_id,direction,t_start_ms,t_end_ms,mileage_min,mileage_max,"
            "point_count,avg_speed FROM tracks WHERE direction=2",
            con,
            dtype={"track_id": "string"},
        )


def _load_selected_trajectories(
    db_path: str | Path, track_ids: Iterable[str]
) -> dict[str, pd.DataFrame]:
    ids = [str(value) for value in track_ids]
    trajectories: dict[str, pd.DataFrame] = {}
    if not ids:
        return trajectories
    with _connect_read_only(db_path) as con:
        for offset in range(0, len(ids), 400):
            batch = ids[offset : offset + 400]
            placeholders = ",".join("?" for _ in batch)
            points = pd.read_sql_query(
                "SELECT track_id,time_ms,mileage,speed,lane,direction FROM fiber_points "
                f"WHERE direction=2 AND track_id IN ({placeholders}) ORDER BY track_id,time_ms",
                con,
                params=batch,
                dtype={"track_id": "string"},
            )
            for track_id, frame in points.groupby(points["track_id"].astype(str), sort=False):
                trajectories[str(track_id)] = frame.rename(
                    columns={
                        "time_ms": "TIME",
                        "mileage": "Tpointno",
                        "speed": "Speed",
                        "lane": "Wayno",
                        "direction": "Direct",
                    }
                ).reset_index(drop=True)
    return trajectories


def _trajectory_quality(frame: pd.DataFrame) -> dict[str, Any]:
    ordered = frame.sort_values("TIME").drop_duplicates("TIME", keep="last")
    duration_s = (int(ordered["TIME"].iloc[-1]) - int(ordered["TIME"].iloc[0])) / 1000.0
    time_diffs = ordered["TIME"].diff().dropna() / 1000.0
    mileage_diffs = ordered["Tpointno"].diff().dropna()
    speed = pd.to_numeric(ordered["Speed"], errors="coerce")
    return {
        "point_count": int(len(ordered)),
        "duration_s": float(duration_s),
        "duplicate_time_count": int(len(frame) - len(ordered)),
        "p95_sampling_gap_s": float(time_diffs.quantile(0.95)),
        "direction_monotonic_share": float((mileage_diffs <= 0).mean()),
        "valid_speed_share": float(speed.between(0, 55).mean()),
        "eligible": bool(
            len(ordered) >= 300
            and duration_s >= 120
            and time_diffs.quantile(0.95) <= 0.5
            and (mileage_diffs <= 0).mean() >= 0.90
            and speed.between(0, 55).mean() >= 0.99
        ),
    }


def select_training_trajectories(
    db_path: str | Path = DEFAULT_DB,
    *,
    owner_count: int = 240,
    random_seed: int = RANDOM_SEED,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, Any]]:
    summaries = _load_track_summaries(db_path)
    summaries["duration_s"] = (summaries["t_end_ms"] - summaries["t_start_ms"]) / 1000.0
    eligible_summary = summaries.loc[
        summaries["point_count"].ge(300)
        & summaries["duration_s"].ge(120)
        & ~summaries["track_id"].astype(str).isin(EXTERNAL_IDS)
    ].copy()
    rng = np.random.default_rng(random_seed)
    candidate_ids = eligible_summary["track_id"].astype(str).to_numpy()
    rng.shuffle(candidate_ids)
    load_count = min(len(candidate_ids), max(owner_count + 80, int(owner_count * 1.4)))
    loaded = _load_selected_trajectories(db_path, candidate_ids[:load_count])
    quality_rows = []
    kept: dict[str, pd.DataFrame] = {}
    for track_id in candidate_ids[:load_count]:
        frame = loaded.get(str(track_id))
        if frame is None:
            continue
        quality = _trajectory_quality(frame)
        quality_rows.append({"track_id": str(track_id), **quality})
        if quality["eligible"] and len(kept) < owner_count:
            kept[str(track_id)] = frame.sort_values("TIME").drop_duplicates("TIME", keep="last").reset_index(drop=True)
    if len(kept) < 30:
        raise RuntimeError(f"可用长轨迹不足：仅 {len(kept)} 条")
    quality_table = pd.DataFrame(quality_rows)
    report = {
        "database_track_count_direction_2": int(len(summaries)),
        "summary_eligible_count": int(len(eligible_summary)),
        "loaded_for_quality_check": int(len(loaded)),
        "selected_owner_count": int(len(kept)),
        "excluded_external_truth_ids": sorted(EXTERNAL_IDS),
        "quality_pass_rate": float(quality_table["eligible"].mean()),
        "median_duration_s": float(quality_table.loc[quality_table["eligible"], "duration_s"].median()),
        "median_point_count": float(quality_table.loc[quality_table["eligible"], "point_count"].median()),
    }
    return kept, quality_table, report


def assign_owner_splits(
    owner_ids: Iterable[str], random_seed: int = RANDOM_SEED
) -> pd.DataFrame:
    owners = np.asarray(sorted(str(value) for value in owner_ids), dtype=object)
    rng = np.random.default_rng(random_seed)
    rng.shuffle(owners)
    n = len(owners)
    n_train = int(round(n * 0.70))
    n_validation = int(round(n * 0.15))
    splits = ["train"] * n_train + ["validation"] * n_validation + ["test"] * (n - n_train - n_validation)
    return pd.DataFrame({"parent_track_id": owners, "split": splits})


def random_cut_fragments(
    trajectories: dict[str, pd.DataFrame],
    assignments: pd.DataFrame,
    *,
    cuts_per_owner: int = 2,
    gap_choices_s: tuple[float, ...] = (1, 2, 5, 10, 20, 30, 45, 60),
    random_seed: int = RANDOM_SEED,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    split_by_owner = assignments.set_index("parent_track_id")["split"].to_dict()
    rng = np.random.default_rng(random_seed)
    fragments: dict[str, pd.DataFrame] = {}
    rows: list[dict[str, Any]] = []
    for owner, frame in trajectories.items():
        start_ms, end_ms = int(frame["TIME"].iloc[0]), int(frame["TIME"].iloc[-1])
        duration_s = (end_ms - start_ms) / 1000.0
        valid_gaps = [gap for gap in gap_choices_s if gap <= duration_s - 40]
        if not valid_gaps:
            continue
        for cut_index in range(cuts_per_owner):
            # 分层覆盖短缺口与长缺口，避免随机抽样后长缺口正样本过少。
            preferred = (
                [gap for gap in valid_gaps if gap <= 20]
                if cut_index % 2 == 0
                else [gap for gap in valid_gaps if gap >= 20]
            )
            gap_s = float(rng.choice(preferred or valid_gaps))
            earliest = start_ms + 15_000
            latest = end_ms - int(gap_s * 1000) - 15_000
            if latest <= earliest:
                continue
            cut_ms = int(rng.integers(earliest, latest + 1))
            source = frame.loc[frame["TIME"].le(cut_ms)].copy()
            target = frame.loc[frame["TIME"].ge(cut_ms + int(gap_s * 1000))].copy()
            if len(source) < 40 or len(target) < 40:
                continue
            source_id = f"{owner}__C{cut_index + 1}_A"
            target_id = f"{owner}__C{cut_index + 1}_B"
            fragments[source_id] = source
            fragments[target_id] = target
            rows.append(
                {
                    "parent_track_id": owner,
                    "split": split_by_owner[owner],
                    "cut_index": cut_index + 1,
                    "requested_gap_s": gap_s,
                    "source_fragment_id": source_id,
                    "target_fragment_id": target_id,
                    "source_points": len(source),
                    "target_points": len(target),
                }
            )
    return fragments, pd.DataFrame(rows)


def _candidate_from_profiles(
    target_id: str, source: FragmentProfile, target: FragmentProfile
) -> Candidate:
    gap_s = (target.head.start_time_ms - source.tail.end_time_ms) / 1000.0
    distance_m = abs(target.head.start_position_m - source.tail.end_position_m)
    if gap_s > 0.05:
        speed_kmh = distance_m / gap_s * 3.6
    else:
        speed_kmh = (source.tail.speed_mean_kmh + target.head.speed_mean_kmh) / 2.0
    return Candidate(str(target_id), float(gap_s), float(distance_m), float(speed_kmh))


def make_phase2_features(
    source: FragmentProfile, target: FragmentProfile, candidate: Candidate
) -> np.ndarray:
    base = make_edge_features(source, target, candidate)
    raw_gap_s = float(candidate.gap_seconds)
    overlap_s = max(-raw_gap_s, 0.0)
    direction_match = float(source.tail.direction == target.head.direction)
    sign = -1.0 if int(source.tail.direction) == 2 else 1.0
    effective_gap_s = max(raw_gap_s, 0.0)
    predicted_position = (
        source.tail.end_position_m
        + sign * (source.tail.speed_mean_kmh / 3.6) * effective_gap_s
    )
    directional_residual = abs(target.head.start_position_m - predicted_position)
    endpoint_mean = (source.tail.speed_mean_kmh + target.head.speed_mean_kmh) / 2.0
    extra = np.asarray(
        [
            raw_gap_s,
            candidate.gap_distance_m,
            candidate.gap_speed_kmh,
            source.tail.speed_mean_kmh,
            target.head.speed_mean_kmh,
            abs(source.tail.speed_mean_kmh - target.head.speed_mean_kmh),
            abs(candidate.gap_speed_kmh - endpoint_mean),
            abs(source.tail.dominant_lane - target.head.dominant_lane),
            overlap_s,
            direction_match,
            source.total_duration_s,
            target.total_duration_s,
            directional_residual,
            directional_residual / max(candidate.gap_distance_m, 1.0),
        ],
        dtype=float,
    )
    return np.nan_to_num(np.r_[base, extra], nan=0.0, posinf=0.0, neginf=0.0)


def make_checkpoint_features(
    target_frame: pd.DataFrame,
    checkpoints: list[dict[str, float]],
) -> np.ndarray:
    if not checkpoints:
        return np.asarray([0.0, 120.0, 120.0, 120.0, 5000.0, 3.0])
    frame = target_frame.sort_values("TIME").drop_duplicates("TIME", keep="last")
    time_errors: list[float] = []
    mileage_errors: list[float] = []
    lane_deltas: list[float] = []
    for checkpoint in checkpoints:
        mileage = float(checkpoint["mileage"])
        capture_ms = int(checkpoint["time_ms"])
        nearest_position = frame.iloc[(frame["Tpointno"] - mileage).abs().argmin()]
        nearest_time = frame.iloc[(frame["TIME"] - capture_ms).abs().argmin()]
        time_errors.append(abs(int(nearest_position["TIME"]) - capture_ms) / 1000.0)
        mileage_errors.append(abs(float(nearest_time["Tpointno"]) - mileage))
        lane_deltas.append(abs(int(nearest_position["Wayno"]) - int(checkpoint["lane"])))
    return np.asarray(
        [
            float(len(checkpoints)),
            float(np.min(time_errors)),
            float(np.median(time_errors)),
            float(np.max(time_errors)),
            float(np.median(mileage_errors)),
            float(np.median(lane_deltas)),
        ],
        dtype=float,
    )


def build_edge_samples(
    fragments: dict[str, pd.DataFrame],
    cut_table: pd.DataFrame,
    trajectories: dict[str, pd.DataFrame],
    assignments: pd.DataFrame,
    *,
    negatives_per_positive: int = 4,
) -> pd.DataFrame:
    config = StitchingConfig(max_gap_seconds=120, max_gap_distance_m=5000, candidate_policy="relaxed")
    profiles = {key: extract_fragment_profile(frame, config) for key, frame in fragments.items()}
    positive_specs = [
        (row.source_fragment_id, row.target_fragment_id, row.parent_track_id, row.split)
        for row in cut_table.itertuples(index=False)
    ]
    owners_by_split = {
        split: group["parent_track_id"].astype(str).tolist()
        for split, group in assignments.groupby("split", sort=False)
    }
    records: list[dict[str, Any]] = []
    rng = np.random.default_rng(RANDOM_SEED + 17)

    def add_record(
        source_id: str,
        target_id: str,
        source_owner: str,
        target_owner: str,
        split: str,
        label: int,
        sample_type: str,
        *,
        source_profile: FragmentProfile | None = None,
        target_profile: FragmentProfile | None = None,
        target_frame: pd.DataFrame | None = None,
        checkpoints: list[dict[str, float]] | None = None,
    ):
        source = source_profile or profiles[source_id]
        target = target_profile or profiles[target_id]
        candidate = _candidate_from_profiles(target_id, source, target)
        raster_feature = make_phase2_features(source, target, candidate)
        checkpoint_feature = make_checkpoint_features(
            target_frame if target_frame is not None else fragments[target_id],
            checkpoints or [],
        )
        feature = np.r_[raster_feature, checkpoint_feature]
        records.append(
            {
                "source_fragment_id": source_id,
                "target_fragment_id": target_id,
                "source_parent_track_id": source_owner,
                "target_parent_track_id": target_owner,
                "split": split,
                "label": int(label),
                "sample_type": sample_type,
                **dict(zip(FEATURE_NAMES, feature)),
            }
        )

    for source_id, positive_target_id, owner, split in positive_specs:
        source = profiles[source_id]
        positive = profiles[positive_target_id]
        positive_frame = fragments[positive_target_id]
        checkpoint_indices = sorted(
            set(
                [
                    min(len(positive_frame) - 1, max(0, int(len(positive_frame) * 0.20))),
                    min(len(positive_frame) - 1, max(0, int(len(positive_frame) * 0.65))),
                ]
            )
        )
        pseudo_checkpoints = []
        for index in checkpoint_indices:
            point = positive_frame.iloc[index]
            lane_noise = int(
                rng.choice(
                    [-2, -1, 0, 1, 2],
                    p=[0.05, 0.15, 0.60, 0.15, 0.05],
                )
            )
            pseudo_checkpoints.append(
                {
                    # 模拟卡口/光栅系统之间常见的数秒时间偏差，避免正样本永远为0。
                    "time_ms": int(point["TIME"] + np.clip(rng.normal(0, 2200), -5000, 5000)),
                    "mileage": float(point["Tpointno"]),
                    # 卡口与光栅车道映射并不总是完全一致，显式模拟观测误差。
                    "lane": int(np.clip(int(point["Wayno"]) + lane_noise, 1, 4)),
                }
            )
        add_record(
            source_id,
            positive_target_id,
            owner,
            owner,
            split,
            1,
            "random_cut_positive",
            target_frame=positive_frame,
            checkpoints=pseudo_checkpoints,
        )
        positive_candidate = _candidate_from_profiles(positive_target_id, source, positive)
        target_start_ms = int(positive.head.start_time_ms)
        choices: list[tuple[float, str, int]] = []
        # 在相同绝对时刻从其他车辆截取后段。这样负样本与正样本拥有近似
        # 相同的时间缺口，模型无法仅凭 gap_time 区分类别。
        for target_owner in owners_by_split[split]:
            if target_owner == owner:
                continue
            frame = trajectories[target_owner]
            times = frame["TIME"].to_numpy(dtype=np.int64)
            index = int(np.searchsorted(times, target_start_ms, side="left"))
            if index >= len(frame) - 40:
                continue
            first = frame.iloc[index]
            gap_s = (int(first["TIME"]) - int(source.tail.end_time_ms)) / 1000.0
            if not (0.05 <= gap_s <= 120):
                continue
            distance_m = abs(float(first["Tpointno"]) - source.tail.end_position_m)
            gap_speed = distance_m / gap_s * 3.6
            if distance_m > 5000 or gap_speed > 220:
                continue
            endpoint_speed = float(first["Speed"]) * 3.6
            lane_delta = abs(source.tail.dominant_lane - int(first["Wayno"]))
            sign = -1.0 if int(source.tail.direction) == 2 else 1.0
            predicted_position = source.tail.end_position_m + sign * (
                source.tail.speed_mean_kmh / 3.6
            ) * gap_s
            residual_norm = abs(float(first["Tpointno"]) - predicted_position) / max(distance_m, 1.0)
            hardness = (
                abs(gap_s - positive_candidate.gap_seconds) / 10.0
                + residual_norm
                + abs(endpoint_speed - source.tail.speed_mean_kmh) / 50.0
                + 0.15 * lane_delta
            )
            choices.append((hardness, target_owner, index))
        added = 0
        for _, target_owner, index in sorted(choices):
            target_frame = trajectories[target_owner].iloc[index:].copy()
            try:
                target_profile = extract_fragment_profile(target_frame, config)
            except Exception:
                continue
            target_id = f"{target_owner}__ALIGNED_NEG_FOR__{source_id}"
            add_record(
                source_id,
                target_id,
                owner,
                target_owner,
                split,
                0,
                "time_aligned_hard_negative",
                source_profile=source,
                target_profile=target_profile,
                target_frame=target_frame,
                checkpoints=pseudo_checkpoints,
            )
            added += 1
            if added >= negatives_per_positive:
                break
    samples = pd.DataFrame(records)
    if samples.empty or samples["label"].nunique() != 2:
        raise RuntimeError("未能构造同时包含正负类别的边样本")
    return samples


def _model_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float, split: str) -> dict[str, Any]:
    prediction = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    return {
        "split": split,
        "samples": int(len(labels)),
        "positives": int((labels == 1).sum()),
        "negatives": int((labels == 0).sum()),
        "precision": float(precision_score(labels, prediction, zero_division=0)),
        "recall": float(recall_score(labels, prediction, zero_division=0)),
        "f1": float(f1_score(labels, prediction, zero_division=0)),
        "accuracy": float(accuracy_score(labels, prediction)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "hard_negative_false_positive_rate": float(fp / max(fp + tn, 1)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def choose_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, pd.DataFrame]:
    rows = []
    for threshold in np.linspace(0.05, 0.95, 181):
        metrics = _model_metrics(labels, probabilities, float(threshold), "validation")
        rows.append({"threshold": float(threshold), **metrics})
    table = pd.DataFrame(rows)
    best = table.sort_values(
        ["f1", "hard_negative_false_positive_rate", "threshold"],
        ascending=[False, True, False],
    ).iloc[0]
    return float(best["threshold"]), table


def _fit_rf(x: pd.DataFrame, y: pd.Series, random_seed: int = RANDOM_SEED, **overrides) -> RandomForestClassifier:
    params = dict(
        n_estimators=300,
        max_depth=12,
        min_samples_split=2,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=random_seed,
        n_jobs=-1,
    )
    params.update(overrides)
    model = RandomForestClassifier(**params)
    model.fit(x, y)
    return model


def _real_checkpoints(audit) -> list[dict[str, float]]:
    rows = audit.checkpoint_rows.loc[
        audit.checkpoint_rows["gantry_key"].isin(["KKJK-23", "KKJK-21"])
    ]
    return [
        {
            "time_ms": int(row.capture_time_ms),
            "mileage": float(row.capture_mileage),
            "lane": int(row.truth_lane),
        }
        for row in rows.itertuples(index=False)
    ]


def _external_edge_rows(audit) -> pd.DataFrame:
    config = StitchingConfig(max_gap_seconds=120, max_gap_distance_m=5000, candidate_policy="relaxed")
    profiles = {track_id: extract_fragment_profile(frame, config) for track_id, frame in audit.trajectories.items()}
    specs = [
        (ID_1, ID_3, "confirmed_positive", 1),
        (ID_1, ID_2_EXCLUDED, "diagnostic_only_no_gate", pd.NA),
        (ID_2_EXCLUDED, ID_3, "diagnostic_only_no_gate", pd.NA),
    ]
    rows = []
    checkpoints = _real_checkpoints(audit)
    for source_id, target_id, role, label in specs:
        source, target = profiles[source_id], profiles[target_id]
        candidate = _candidate_from_profiles(target_id, source, target)
        raster_feature = make_phase2_features(source, target, candidate)
        checkpoint_feature = make_checkpoint_features(audit.trajectories[target_id], checkpoints)
        rows.append(
            {
                "source_track_id": source_id,
                "target_track_id": target_id,
                "role": role,
                "label": label,
                **dict(zip(FEATURE_NAMES, np.r_[raster_feature, checkpoint_feature])),
            }
        )
    return pd.DataFrame(rows)


def build_external_candidate_pool(db_path: str | Path, audit) -> tuple[pd.DataFrame, dict[str, FragmentProfile]]:
    config = StitchingConfig(max_gap_seconds=120, max_gap_distance_m=5000, candidate_policy="relaxed")
    source_frame = audit.trajectories[ID_1]
    source_profile = extract_fragment_profile(source_frame, config)
    start_ms = int(source_profile.tail.end_time_ms)
    with _connect_read_only(db_path) as con:
        rows = con.execute(
            "SELECT DISTINCT t.track_id FROM tracks t JOIN fiber_points f "
            "ON f.track_id=t.track_id AND f.direction=t.direction AND f.time_ms=t.t_start_ms "
            "WHERE t.direction=2 AND t.t_start_ms>? AND t.t_start_ms<=? "
            "AND ABS(f.mileage-?)<=5000 ORDER BY t.t_start_ms LIMIT 400",
            (start_ms, start_ms + 120_000, float(source_profile.tail.end_position_m)),
        ).fetchall()
    ids = [str(row[0]) for row in rows]
    if ID_3 not in ids:
        ids.append(ID_3)
    trajectories = _load_selected_trajectories(db_path, ids)
    profiles: dict[str, FragmentProfile] = {}
    records = []
    checkpoints = _real_checkpoints(audit)
    for target_id, frame in trajectories.items():
        try:
            target = extract_fragment_profile(frame, config)
        except Exception:
            continue
        candidate = _candidate_from_profiles(target_id, source_profile, target)
        if not (0.05 <= candidate.gap_seconds <= 120):
            continue
        if candidate.gap_distance_m > 5000 or candidate.gap_speed_kmh > 240:
            continue
        if source_profile.tail.direction != target.head.direction:
            continue
        profiles[target_id] = target
        raster_feature = make_phase2_features(source_profile, target, candidate)
        checkpoint_feature = make_checkpoint_features(frame, checkpoints)
        records.append(
            {
                "source_track_id": ID_1,
                "target_track_id": target_id,
                **dict(zip(FEATURE_NAMES, np.r_[raster_feature, checkpoint_feature])),
            }
        )
    return pd.DataFrame(records), profiles


def run_hyperparameter_sensitivity(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    external_edges: pd.DataFrame,
) -> pd.DataFrame:
    experiments = [
        ("baseline", {}),
        ("n_estimators=100", {"n_estimators": 100}),
        ("n_estimators=500", {"n_estimators": 500}),
        ("max_depth=6", {"max_depth": 6}),
        ("max_depth=20", {"max_depth": 20}),
        ("max_depth=None", {"max_depth": None}),
        ("min_samples_leaf=1", {"min_samples_leaf": 1}),
        ("min_samples_leaf=5", {"min_samples_leaf": 5}),
        ("min_samples_leaf=10", {"min_samples_leaf": 10}),
        ("max_features=0.5", {"max_features": 0.5}),
        ("max_features=1.0", {"max_features": 1.0}),
        ("class_weight=balanced", {"class_weight": "balanced"}),
        ("class_weight=None", {"class_weight": None}),
    ]
    x_train, y_train = train[list(FEATURE_NAMES)], train["label"]
    x_val, y_val = validation[list(FEATURE_NAMES)], validation["label"].to_numpy()
    x_external = external_edges[list(FEATURE_NAMES)]
    rows = []
    for name, overrides in experiments:
        model = _fit_rf(x_train, y_train, **overrides)
        probability = model.predict_proba(x_val)[:, 1]
        threshold, _ = choose_threshold(y_val, probability)
        metrics = _model_metrics(y_val, probability, threshold, "validation")
        external_probability = model.predict_proba(x_external)[:, 1]
        lookup = {
            (row.source_track_id, row.target_track_id): float(probability)
            for row, probability in zip(external_edges.itertuples(index=False), external_probability)
        }
        rows.append(
            {
                "experiment": name,
                "threshold": threshold,
                **{key: metrics[key] for key in ("pr_auc", "roc_auc", "precision", "recall", "f1", "hard_negative_false_positive_rate")},
                "truth_1_to_3_probability": lookup[(ID_1, ID_3)],
                "diagnostic_1_to_2_probability": lookup[(ID_1, ID_2_EXCLUDED)],
                "diagnostic_2_to_3_probability": lookup[(ID_2_EXCLUDED, ID_3)],
            }
        )
    return pd.DataFrame(rows)


def run_ablation(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    groups = {
        "仅原始时空+方向修正": list(EXTRA_FEATURE_NAMES),
        "断点运动学": list(EDGE_FEATURE_NAMES[:9]) + list(EXTRA_FEATURE_NAMES),
        "运动学+局部行为": list(EDGE_FEATURE_NAMES[:29]) + list(EXTRA_FEATURE_NAMES),
        "全部光栅但不含卡口": list(EDGE_FEATURE_NAMES) + list(EXTRA_FEATURE_NAMES),
        "全部光栅+卡口特征": list(FEATURE_NAMES),
        "去除旧位置外推特征": [name for name in FEATURE_NAMES if name != "pos_residual_norm"],
    }
    rows = []
    for group_name, features in groups.items():
        model = _fit_rf(train[features], train["label"], n_estimators=220)
        probability = model.predict_proba(validation[features])[:, 1]
        threshold, _ = choose_threshold(validation["label"].to_numpy(), probability)
        metrics = _model_metrics(validation["label"].to_numpy(), probability, threshold, "validation")
        rows.append({"feature_group": group_name, "feature_count": len(features), "threshold": threshold, **metrics})
    return pd.DataFrame(rows)


def build_response_curves(
    test: pd.DataFrame, probabilities: np.ndarray, top_features: list[str]
) -> pd.DataFrame:
    work = test.copy()
    work["probability"] = probabilities
    rows = []
    for feature in top_features:
        values = pd.to_numeric(work[feature], errors="coerce")
        try:
            bins = pd.qcut(values, q=min(8, values.nunique()), duplicates="drop")
        except ValueError:
            continue
        grouped = work.assign(_bin=bins).groupby("_bin", observed=True)
        for interval, group in grouped:
            rows.append(
                {
                    "feature": feature,
                    "bin": str(interval),
                    "feature_mean": float(group[feature].mean()),
                    "mean_probability": float(group["probability"].mean()),
                    "positive_rate": float(group["label"].mean()),
                    "sample_count": int(len(group)),
                }
            )
    return pd.DataFrame(rows)


def build_phase2_figure(bundle_data: dict[str, Any]) -> go.Figure:
    metrics = bundle_data["metrics"]
    importance = (
        bundle_data["feature_importance"]
        .sort_values("rf_impurity_importance", ascending=False)
        .head(12)
        .sort_values("rf_impurity_importance")
    )
    sensitivity = bundle_data["hyperparameter_sensitivity"]
    external = bundle_data["external_candidates"].head(10).sort_values("probability")
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("分组独立数据集指标", "随机森林内置重要性 Top 12", "超参数敏感性", "#1 的候选后继概率 Top 10"),
        horizontal_spacing=0.15,
        vertical_spacing=0.18,
    )
    for metric, color in (("pr_auc", "#2563A6"), ("f1", "#D18F1B"), ("recall", "#7A5195")):
        fig.add_trace(go.Bar(x=metrics["split"], y=metrics[metric], name=metric, marker_color=color), row=1, col=1)
    fig.add_trace(
        go.Bar(
            x=importance["rf_impurity_importance"],
            y=importance["feature"],
            orientation="h",
            name="RF内置重要性",
            marker_color="#3A7D6A",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=sensitivity["experiment"],
            y=sensitivity["pr_auc"],
            mode="markers+lines",
            name="验证集PR-AUC",
            marker=dict(color="#2563A6", size=9),
        ),
        row=2,
        col=1,
    )
    colors = ["#C43D4D" if value == ID_3 else "#7B818A" for value in external["target_track_id"]]
    fig.add_trace(
        go.Bar(
            x=external["probability"],
            y=external["target_track_id"].map(lambda value: "#3 真值" if value == ID_3 else str(value)[-8:]),
            orientation="h",
            name="候选概率",
            marker_color=colors,
        ),
        row=2,
        col=2,
    )
    fig.update_yaxes(range=[0, 1.05], row=1, col=1)
    fig.update_yaxes(range=[0, 1.05], row=2, col=1)
    fig.update_xaxes(tickangle=-35, row=2, col=1)
    fig.update_xaxes(range=[0, 1.05], title_text="随机森林概率", row=2, col=2)
    fig.update_layout(
        title=dict(text="第二阶段：随机切割随机森林与独立真值验收", subtitle=dict(text="按父轨迹分组划分；GPS不进入模型；#2仅诊断、不设硬门槛")),
        height=980,
        barmode="group",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Microsoft YaHei, Arial, sans-serif", color="#202124"),
        legend=dict(orientation="h", y=1.06),
        margin=dict(l=80, r=35, t=145, b=100),
    )
    fig.update_xaxes(gridcolor="#EEF0F2")
    fig.update_yaxes(gridcolor="#E5E7EB")
    return fig


def run_phase2_random_forest(
    db_path: str | Path = DEFAULT_DB,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT,
    owner_count: int = 240,
    cuts_per_owner: int = 2,
    write_outputs: bool = True,
) -> Phase2Bundle:
    trajectories, quality_table, quality_report = select_training_trajectories(
        db_path, owner_count=owner_count
    )
    assignments = assign_owner_splits(trajectories)
    fragments, cut_table = random_cut_fragments(
        trajectories, assignments, cuts_per_owner=cuts_per_owner
    )
    samples = build_edge_samples(
        fragments, cut_table, trajectories, assignments
    )
    split_sets = {
        split: samples.loc[samples["split"].eq(split)].reset_index(drop=True)
        for split in ("train", "validation", "test")
    }
    for split, frame in split_sets.items():
        if frame.empty or frame["label"].nunique() != 2:
            raise RuntimeError(f"{split} 集类别不足")

    model = _fit_rf(split_sets["train"][list(FEATURE_NAMES)], split_sets["train"]["label"])
    validation_probability = model.predict_proba(split_sets["validation"][list(FEATURE_NAMES)])[:, 1]
    threshold, threshold_sensitivity = choose_threshold(
        split_sets["validation"]["label"].to_numpy(), validation_probability
    )
    metric_rows = []
    probabilities_by_split = {}
    for split, frame in split_sets.items():
        probability = model.predict_proba(frame[list(FEATURE_NAMES)])[:, 1]
        probabilities_by_split[split] = probability
        metric_rows.append(_model_metrics(frame["label"].to_numpy(), probability, threshold, split))
    metrics = pd.DataFrame(metric_rows)

    raster_only_features = tuple(EDGE_FEATURE_NAMES) + EXTRA_FEATURE_NAMES
    raster_only_model = _fit_rf(
        split_sets["train"][list(raster_only_features)],
        split_sets["train"]["label"],
    )
    raster_validation_probability = raster_only_model.predict_proba(
        split_sets["validation"][list(raster_only_features)]
    )[:, 1]
    raster_only_threshold, _ = choose_threshold(
        split_sets["validation"]["label"].to_numpy(),
        raster_validation_probability,
    )
    raster_only_metric_rows = []
    for split, frame in split_sets.items():
        probability = raster_only_model.predict_proba(
            frame[list(raster_only_features)]
        )[:, 1]
        raster_only_metric_rows.append(
            _model_metrics(
                frame["label"].to_numpy(), probability, raster_only_threshold, split
            )
        )
    raster_only_metrics = pd.DataFrame(raster_only_metric_rows)

    permutation = permutation_importance(
        model,
        split_sets["test"][list(FEATURE_NAMES)],
        split_sets["test"]["label"],
        scoring="average_precision",
        n_repeats=8,
        random_state=RANDOM_SEED,
        # Windows joblib 的进程资源跟踪器无法编码含中文的工作目录。
        # 置换重要性数据量较小，使用单进程可避免路径编码问题且保证复现。
        n_jobs=1,
    )
    feature_importance = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "importance_mean": permutation.importances_mean,
            "importance_std": permutation.importances_std,
            "rf_impurity_importance": model.feature_importances_,
        }
    ).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    audit = run_audit(write_outputs=False)
    external_diagnostics = _external_edge_rows(audit)
    hyperparameter_sensitivity = run_hyperparameter_sensitivity(
        split_sets["train"], split_sets["validation"], external_diagnostics
    )
    ablation = run_ablation(split_sets["train"], split_sets["validation"])
    response_curves = build_response_curves(
        split_sets["test"], probabilities_by_split["test"], feature_importance.head(5)["feature"].tolist()
    )

    candidate_features, _ = build_external_candidate_pool(db_path, audit)
    if candidate_features.empty:
        raise RuntimeError("#1 未召回任何物理候选后继")
    candidate_features["probability"] = model.predict_proba(candidate_features[list(FEATURE_NAMES)])[:, 1]
    candidate_features = candidate_features.sort_values("probability", ascending=False).reset_index(drop=True)
    candidate_features["source_rank"] = np.arange(1, len(candidate_features) + 1)
    candidate_features["predicted_positive"] = candidate_features["probability"].ge(threshold)
    truth_rows = candidate_features.loc[candidate_features["target_track_id"].eq(ID_3)]
    truth_recalled = not truth_rows.empty
    truth_probability = float(truth_rows.iloc[0]["probability"]) if truth_recalled else None
    truth_rank = int(truth_rows.iloc[0]["source_rank"]) if truth_recalled else None
    gates = {
        "candidate_recalled": truth_recalled,
        "predicted_positive": bool(truth_recalled and truth_probability >= threshold),
        "source_rank_is_1": bool(truth_recalled and truth_rank == 1),
        "selected_edge_is_1_to_3": bool(truth_recalled and truth_rank == 1 and truth_probability >= threshold),
    }
    acceptance = {
        "truth_edge": [ID_1, ID_3],
        "threshold": threshold,
        "truth_probability": truth_probability,
        "truth_source_rank": truth_rank,
        "candidate_count": int(len(candidate_features)),
        "gates": gates,
        "passed": bool(all(gates.values())),
        "id2_policy": "diagnostic_only_not_an_acceptance_gate",
        "gps_policy": "excluded_from_model_features",
    }
    diagnostic_probability = model.predict_proba(external_diagnostics[list(FEATURE_NAMES)])[:, 1]
    external_diagnostics["probability"] = diagnostic_probability
    external_diagnostics["threshold"] = threshold
    external_diagnostics["predicted_positive"] = diagnostic_probability >= threshold
    external_diagnostics["acceptance_gate"] = external_diagnostics["role"].eq("confirmed_positive")

    owner_overlap = (
        assignments.groupby("parent_track_id")["split"].nunique().gt(1).sum()
    )
    quality_report.update(
        {
            "cut_pair_count": int(len(cut_table)),
            "edge_sample_count": int(len(samples)),
            "positive_edge_count": int(samples["label"].sum()),
            "negative_edge_count": int((samples["label"] == 0).sum()),
            "owner_split_overlap_count": int(owner_overlap),
            "external_truth_id_leakage_count": int(
                assignments["parent_track_id"].isin(EXTERNAL_IDS).sum()
            ),
            "feature_count": len(FEATURE_NAMES),
            "gps_feature_count": 0,
            "checkpoint_feature_count": len(CHECKPOINT_FEATURE_NAMES),
        }
    )
    figure = build_phase2_figure(
        {
            "metrics": metrics,
            "feature_importance": feature_importance,
            "hyperparameter_sensitivity": hyperparameter_sensitivity,
            "external_candidates": candidate_features,
        }
    )
    bundle = Phase2Bundle(
        model=model,
        threshold=threshold,
        samples=samples,
        split_assignments=assignments,
        metrics=metrics,
        hyperparameter_sensitivity=hyperparameter_sensitivity,
        threshold_sensitivity=threshold_sensitivity,
        feature_importance=feature_importance,
        ablation=ablation,
        response_curves=response_curves,
        external_candidates=candidate_features,
        external_diagnostics=external_diagnostics,
        acceptance=acceptance,
        quality_report=quality_report,
        figure=figure,
    )
    if write_outputs:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        samples.to_parquet(output / "random_cut_edge_samples.parquet", index=False)
        samples.to_csv(output / "random_cut_edge_samples.csv", index=False, encoding="utf-8-sig")
        assignments.to_csv(output / "parent_track_split_assignments.csv", index=False, encoding="utf-8-sig")
        quality_table.to_csv(output / "trajectory_quality_profile.csv", index=False, encoding="utf-8-sig")
        cut_table.to_csv(output / "random_cut_manifest.csv", index=False, encoding="utf-8-sig")
        metrics.to_csv(output / "random_forest_metrics.csv", index=False, encoding="utf-8-sig")
        hyperparameter_sensitivity.to_csv(output / "hyperparameter_sensitivity.csv", index=False, encoding="utf-8-sig")
        threshold_sensitivity.to_csv(output / "threshold_sensitivity.csv", index=False, encoding="utf-8-sig")
        feature_importance.to_csv(output / "feature_importance.csv", index=False, encoding="utf-8-sig")
        ablation.to_csv(output / "feature_group_ablation.csv", index=False, encoding="utf-8-sig")
        response_curves.to_csv(output / "feature_response_curves.csv", index=False, encoding="utf-8-sig")
        candidate_features.to_csv(output / "real_vehicle_candidate_ranking.csv", index=False, encoding="utf-8-sig")
        external_diagnostics.to_csv(output / "real_vehicle_edge_diagnostics.csv", index=False, encoding="utf-8-sig")
        joblib.dump(
            {"model": model, "threshold": threshold, "feature_names": FEATURE_NAMES},
            output / "random_forest_edge_model.joblib",
        )
        joblib.dump(
            {
                "model": raster_only_model,
                "threshold": raster_only_threshold,
                "feature_names": raster_only_features,
            },
            output / "random_forest_raster_only_model.joblib",
        )
        raster_only_metrics.to_csv(
            output / "random_forest_raster_only_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )
        report = {
            "quality_report": quality_report,
            "acceptance": acceptance,
            "metrics": metrics.to_dict("records"),
            "model": {
                "type": "RandomForestClassifier",
                "parameters": model.get_params(),
                "threshold_selected_on": "validation_only",
            },
            "raster_only_fallback": {
                "threshold": raster_only_threshold,
                "feature_count": len(raster_only_features),
                "metrics": raster_only_metrics.to_dict("records"),
                "scope": "used_when_independent_checkpoint_evidence_is_unavailable",
            },
        }
        (output / "phase2_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        figure.write_html(output / "phase2_random_forest_dashboard.html", include_plotlyjs="cdn")
    return bundle


def load_phase2_artifacts(
    output_dir: str | Path = DEFAULT_OUTPUT,
) -> Phase2Bundle:
    """快速加载已验证产物，供 Streamlit 使用，避免每次启动重新训练。"""
    output = Path(output_dir)
    model_artifact = joblib.load(output / "random_forest_edge_model.joblib")
    report = json.loads((output / "phase2_report.json").read_text(encoding="utf-8"))
    samples = pd.read_parquet(output / "random_cut_edge_samples.parquet")
    assignments = pd.read_csv(output / "parent_track_split_assignments.csv", dtype=str)
    metrics = pd.read_csv(output / "random_forest_metrics.csv")
    hyperparameter_sensitivity = pd.read_csv(output / "hyperparameter_sensitivity.csv")
    threshold_sensitivity = pd.read_csv(output / "threshold_sensitivity.csv")
    feature_importance = pd.read_csv(output / "feature_importance.csv")
    ablation = pd.read_csv(output / "feature_group_ablation.csv")
    response_curves = pd.read_csv(output / "feature_response_curves.csv")
    external_candidates = pd.read_csv(output / "real_vehicle_candidate_ranking.csv", dtype={"source_track_id": str, "target_track_id": str})
    external_diagnostics = pd.read_csv(output / "real_vehicle_edge_diagnostics.csv", dtype={"source_track_id": str, "target_track_id": str})
    figure = build_phase2_figure(
        {
            "metrics": metrics,
            "feature_importance": feature_importance,
            "hyperparameter_sensitivity": hyperparameter_sensitivity,
            "external_candidates": external_candidates,
        }
    )
    return Phase2Bundle(
        model=model_artifact["model"],
        threshold=float(model_artifact["threshold"]),
        samples=samples,
        split_assignments=assignments,
        metrics=metrics,
        hyperparameter_sensitivity=hyperparameter_sensitivity,
        threshold_sensitivity=threshold_sensitivity,
        feature_importance=feature_importance,
        ablation=ablation,
        response_curves=response_curves,
        external_candidates=external_candidates,
        external_diagnostics=external_diagnostics,
        acceptance=report["acceptance"],
        quality_report=report["quality_report"],
        figure=figure,
    )


if __name__ == "__main__":
    result = run_phase2_random_forest()
    print(json.dumps({"quality": result.quality_report, "acceptance": result.acceptance}, ensure_ascii=False, indent=2))
