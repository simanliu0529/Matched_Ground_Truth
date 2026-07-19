"""把第二阶段随机森林封装为全库拼接评分器。

有独立卡口证据时使用54特征模型；否则使用同一训练集得到的48特征
纯光栅模型。两个模型的原始概率按各自验证阈值归一化到统一决策尺度，
0.5 始终代表“达到该模型验证阈值”。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from phase2_random_forest import (
    DEFAULT_OUTPUT,
    FEATURE_NAMES,
    make_checkpoint_features,
    make_phase2_features,
)
from src.trajectory_stitching import Candidate, FragmentProfile, StitchingConfig


def _profile_signature(profile: FragmentProfile) -> tuple[int, int, float, float]:
    return (
        int(profile.head.start_time_ms),
        int(profile.tail.end_time_ms),
        round(float(profile.head.start_position_m), 3),
        round(float(profile.tail.end_position_m), 3),
    )


def normalize_probability(probability: float, threshold: float) -> float:
    """分段线性映射，使模型自己的验证阈值统一对应0.5。"""
    probability = float(np.clip(probability, 0.0, 1.0))
    threshold = float(np.clip(threshold, 1e-6, 1 - 1e-6))
    if probability >= threshold:
        return 0.5 + 0.5 * (probability - threshold) / (1.0 - threshold)
    return 0.5 * probability / threshold


def load_checkpoint_evidence(path: str | Path | None) -> dict[str, list[dict[str, Any]]]:
    if path is None or not str(path).strip():
        return {}
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"独立卡口证据文件不存在：{source}")
    payload = json.loads(source.read_text(encoding="utf-8-sig"))
    raw = payload.get("source_track_checkpoints", payload)
    result: dict[str, list[dict[str, Any]]] = {}
    for source_id, events in raw.items():
        result[str(source_id)] = [
            {
                "time_ms": int(event["time_ms"]),
                "mileage": float(event["mileage"]),
                "lane": int(event.get("lane", 2)),
                "label": str(event.get("label", "")),
            }
            for event in events
        ]
    return result


def collect_human_checkpoint_evidence(
    trajectories: Mapping[str, pd.DataFrame],
) -> dict[str, list[dict[str, Any]]]:
    """仅从人工确认的同车牌抓拍中构造源轨迹的未来卡口证据。"""
    by_plate: dict[str, list[dict[str, Any]]] = {}
    plates_by_track: dict[str, set[str]] = {}
    for track_id, frame in trajectories.items():
        for event in frame.attrs.get("checkpoint_events", []):
            level = str(event.get("validation_level", event.get("source", ""))).lower()
            if level not in {"human_confirmed", "confirmed"}:
                continue
            plate = str(event.get("plate", "")).strip()
            if not plate:
                continue
            normalized = {
                "time_ms": int(event["time_ms"]),
                "mileage": float(event["mileage"]),
                "lane": int(event.get("lane", 2)),
                "label": str(event.get("label", "")),
            }
            by_plate.setdefault(plate, []).append(normalized)
            plates_by_track.setdefault(str(track_id), set()).add(plate)
    result: dict[str, list[dict[str, Any]]] = {}
    for track_id, plates in plates_by_track.items():
        source_end = int(trajectories[track_id]["TIME"].max())
        future = [
            event
            for plate in plates
            for event in by_plate.get(plate, [])
            if int(event["time_ms"]) > source_end
        ]
        if future:
            result[track_id] = sorted(future, key=lambda item: item["time_ms"])
    return result


@dataclass
class RandomForestStitchScorer:
    checkpoint_model: Any
    checkpoint_threshold: float
    checkpoint_feature_names: tuple[str, ...]
    raster_model: Any
    raster_threshold: float
    raster_feature_names: tuple[str, ...]
    trajectories: Mapping[str, pd.DataFrame]
    config: StitchingConfig
    checkpoint_evidence_by_source: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    confidence: float = 1.0
    blend_weight: float = 1.0
    edge_audit: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._source_by_signature: dict[tuple[int, int, float, float], str] = {}
        for track_id, frame in self.trajectories.items():
            try:
                ordered = frame.sort_values("TIME")
                signature = (
                    int(ordered["TIME"].iloc[0]),
                    int(ordered["TIME"].iloc[-1]),
                    round(float(ordered["Tpointno"].iloc[0]), 3),
                    round(float(ordered["Tpointno"].iloc[-1]), 3),
                )
            except Exception:
                continue
            self._source_by_signature[signature] = str(track_id)

    @property
    def model_name(self) -> str:
        return "checkpoint_aware_random_forest_with_raster_fallback"

    def score(
        self,
        source: FragmentProfile,
        target: FragmentProfile,
        candidate: Candidate,
    ) -> float:
        return self.score_batch([(source, target, candidate)])[0]

    def score_batch(
        self,
        items: list[tuple[FragmentProfile, FragmentProfile, Candidate]],
    ) -> list[float]:
        """批量构造特征并调用森林，避免每条边重复创建 DataFrame 和遍历 300 棵树。"""
        if not items:
            return []
        prepared: list[dict[str, Any]] = []
        checkpoint_indices: list[int] = []
        checkpoint_rows: list[np.ndarray] = []
        raster_indices: list[int] = []
        raster_rows: list[np.ndarray] = []
        for index, (source, target, candidate) in enumerate(items):
            source_id = self._source_by_signature.get(_profile_signature(source), "")
            target_id = str(candidate.trajectory_id)
            raster_features = make_phase2_features(source, target, candidate)
            checkpoints = self.checkpoint_evidence_by_source.get(source_id, [])
            target_frame = self.trajectories.get(target_id)
            use_checkpoints = bool(checkpoints and target_frame is not None)
            prepared.append({
                "source_id": source_id,
                "target_id": target_id,
                "checkpoints": checkpoints,
                "mode": "checkpoint_aware" if use_checkpoints else "raster_only_fallback",
            })
            if use_checkpoints:
                checkpoint_rows.append(np.r_[
                    raster_features, make_checkpoint_features(target_frame, checkpoints)
                ])
                checkpoint_indices.append(index)
            else:
                raster_rows.append(raster_features)
                raster_indices.append(index)

        raw_probabilities = np.zeros(len(items), dtype=float)
        thresholds = np.zeros(len(items), dtype=float)
        if checkpoint_rows:
            frame = pd.DataFrame(checkpoint_rows, columns=self.checkpoint_feature_names)
            raw_probabilities[checkpoint_indices] = self.checkpoint_model.predict_proba(frame)[:, 1]
            thresholds[checkpoint_indices] = self.checkpoint_threshold
        if raster_rows:
            frame = pd.DataFrame(raster_rows, columns=self.raster_feature_names)
            raw_probabilities[raster_indices] = self.raster_model.predict_proba(frame)[:, 1]
            thresholds[raster_indices] = self.raster_threshold

        normalized_scores = [
            normalize_probability(probability, threshold)
            for probability, threshold in zip(raw_probabilities, thresholds)
        ]
        for metadata, raw_probability, model_threshold, normalized_score in zip(
            prepared, raw_probabilities, thresholds, normalized_scores
        ):
            source_id = metadata["source_id"]
            target_id = metadata["target_id"]
            self.edge_audit[(source_id, target_id)] = {
                "source": source_id,
                "target": target_id,
                "rf_mode": metadata["mode"],
                "raw_probability": float(raw_probability),
                "model_threshold": float(model_threshold),
                "normalized_score": float(normalized_score),
                "checkpoint_count": (
                    len(metadata["checkpoints"])
                    if metadata["mode"] == "checkpoint_aware" else 0
                ),
            }
        return normalized_scores

    def audit_frame(self) -> pd.DataFrame:
        if not self.edge_audit:
            return pd.DataFrame(
                columns=[
                    "source", "target", "rf_mode", "raw_probability",
                    "model_threshold", "normalized_score", "checkpoint_count",
                ]
            )
        return pd.DataFrame(self.edge_audit.values()).sort_values(
            ["source", "normalized_score"], ascending=[True, False]
        ).reset_index(drop=True)


def build_random_forest_stitch_scorer(
    trajectories: Mapping[str, pd.DataFrame],
    config: StitchingConfig,
    *,
    model_dir: str | Path = DEFAULT_OUTPUT,
    checkpoint_evidence_path: str | Path | None = None,
) -> tuple[RandomForestStitchScorer, pd.DataFrame, dict[str, Any]]:
    model_dir = Path(model_dir)
    checkpoint_artifact = joblib.load(model_dir / "random_forest_edge_model.joblib")
    raster_artifact = joblib.load(model_dir / "random_forest_raster_only_model.joblib")
    explicit = load_checkpoint_evidence(checkpoint_evidence_path)
    automatic = collect_human_checkpoint_evidence(trajectories)
    evidence = {
        source_id: events
        for source_id, events in {**automatic, **explicit}.items()
        if source_id in trajectories
    }
    scorer = RandomForestStitchScorer(
        checkpoint_model=checkpoint_artifact["model"],
        checkpoint_threshold=float(checkpoint_artifact["threshold"]),
        checkpoint_feature_names=tuple(checkpoint_artifact["feature_names"]),
        raster_model=raster_artifact["model"],
        raster_threshold=float(raster_artifact["threshold"]),
        raster_feature_names=tuple(raster_artifact["feature_names"]),
        trajectories=trajectories,
        config=config,
        checkpoint_evidence_by_source=evidence,
    )
    report = pd.DataFrame()
    report.attrs.update(
        {
            "training_owner_count": 168,
            "validation_owner_count": 36,
            "model_name": scorer.model_name,
            "checkpoint_source_count": len(evidence),
        }
    )
    metadata = {
        "model_name": scorer.model_name,
        "checkpoint_threshold": scorer.checkpoint_threshold,
        "raster_threshold": scorer.raster_threshold,
        "unified_threshold": 0.5,
        "checkpoint_source_count": len(evidence),
        "explicit_checkpoint_source_count": sum(
            source_id in trajectories for source_id in explicit
        ),
        "human_confirmed_checkpoint_source_count": len(automatic),
        "feature_count_checkpoint": len(FEATURE_NAMES),
        "feature_count_raster": len(raster_artifact["feature_names"]),
    }
    return scorer, report, metadata
