"""可学习的轨迹拼接边评分器：三层特征、困难负样本与概率模型彼此解耦。

边特征分为三层：
  1. 断点运动学连续性（~60% 权重）：A 末尾 3-8s vs B 开头 3-8s
  2. 局部行为形态相似度（~25%）：短窗驾驶风格
  3. 全段风格相似度（~10%）+ 车道拓扑一致性（~5%）

评分策略：物理漏斗仅过滤明显不可能的连接（时间逆序、超大间隔），
速度和距离等连续值不作为硬阈值，而是作为模型特征供其学习。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.trajectory_stitching import (
    Candidate, FragmentProfile, StitchingConfig,
    compute_edge_score,
    extract_fragment_profile, filter_candidates_by_spatiotemporal,
)


EDGE_FEATURE_NAMES = (
    # Tier 1: 断点运动学连续性 (9)
    "speed_delta", "accel_delta", "jerk_delta",
    "speed_trend_delta", "accel_trend_delta",
    "pos_residual_norm", "blind_speed_delta",
    "direction_match", "lane_match",
    # Tier 2: 局部行为形态 (20)
    "speed_p10_delta", "speed_p25_delta", "speed_p50_delta",
    "speed_p75_delta", "speed_p90_delta", "speed_cv_delta",
    "accel_p50_delta", "accel_std_delta",
    "jerk_p10_delta", "jerk_p25_delta", "jerk_p50_delta",
    "jerk_p75_delta", "jerk_p90_delta", "jerk_std_delta",
    "stop_go_delta", "const_speed_delta", "follow_cong_delta",
    "speed_acorr_delta", "accel_acorr_delta",
    "speed_lowfreq_ratio_delta",
    # Tier 3: 全段风格 (4)
    "lane_entropy_delta", "lane_change_rate_delta",
    "dir_ratio_delta", "hist3d_intersection",
    # 车道拓扑 (1)
    "lane_continuity",
)


def make_edge_features(
    source: FragmentProfile, target: FragmentProfile, candidate: Candidate
) -> np.ndarray:
    """将一条候选边编码为三层可解释特征。"""
    h_src, h_tgt = source.head, target.head
    t_src, t_tgt = source.tail, target.tail
    s_src, s_tgt = source.style, target.style

    def _d(a, b, norm=1.0):
        return abs(a - b) / max(norm, 1e-6)

    v_mps = t_src.speed_mean_kmh / 3.6
    a_mps2 = t_src.acceleration_mean_mps2
    gap = abs(candidate.gap_seconds)
    pos_pred = t_src.end_position_m + v_mps * gap + 0.5 * a_mps2 * gap ** 2

    # Tier 1: 断点运动学
    feats = [
        abs(t_src.speed_mean_kmh - h_tgt.speed_mean_kmh),
        abs(t_src.acceleration_mean_mps2 - h_tgt.acceleration_mean_mps2),
        abs(t_src.jerk_mean_mps3 - h_tgt.jerk_mean_mps3),
        abs(t_src.speed_trend_kmhps - h_tgt.speed_trend_kmhps),
        abs(t_src.acceleration_trend_mps3 - h_tgt.acceleration_trend_mps3),
        abs(h_tgt.start_position_m - pos_pred) / max(candidate.gap_distance_m, 1.0),
        abs(candidate.gap_speed_kmh - (t_src.speed_mean_kmh + h_tgt.speed_mean_kmh) / 2) / max(t_src.speed_mean_kmh, 10.0),
        float(t_src.direction == h_tgt.direction),
        float(t_src.dominant_lane == h_tgt.dominant_lane),
    ]

    # Tier 2: 局部行为
    feats += [
        _d(s_src.speed_p10_kmh, s_tgt.speed_p10_kmh, 15.0),
        _d(s_src.speed_p25_kmh, s_tgt.speed_p25_kmh, 15.0),
        _d(s_src.speed_p50_kmh, s_tgt.speed_p50_kmh, 15.0),
        _d(s_src.speed_p75_kmh, s_tgt.speed_p75_kmh, 15.0),
        _d(s_src.speed_p90_kmh, s_tgt.speed_p90_kmh, 15.0),
        _d(s_src.speed_cv, s_tgt.speed_cv, 0.5),
        _d(s_src.acceleration_p50_mps2, s_tgt.acceleration_p50_mps2, 1.0),
        _d(s_src.acceleration_std_mps2, s_tgt.acceleration_std_mps2, 1.0),
        _d(s_src.jerk_p10_mps3, s_tgt.jerk_p10_mps3, 1.0),
        _d(s_src.jerk_p25_mps3, s_tgt.jerk_p25_mps3, 1.0),
        _d(s_src.jerk_p50_mps3, s_tgt.jerk_p50_mps3, 1.0),
        _d(s_src.jerk_p75_mps3, s_tgt.jerk_p75_mps3, 1.0),
        _d(s_src.jerk_p90_mps3, s_tgt.jerk_p90_mps3, 1.0),
        _d(s_src.jerk_std_mps3, s_tgt.jerk_std_mps3, 1.0),
        _d(s_src.stop_go_ratio, s_tgt.stop_go_ratio, 0.3),
        _d(s_src.constant_speed_ratio, s_tgt.constant_speed_ratio, 0.3),
        _d(s_src.following_congestion_ratio, s_tgt.following_congestion_ratio, 0.3),
        _d(s_src.speed_autocorr_lag1, s_tgt.speed_autocorr_lag1, 0.5),
        _d(s_src.accel_autocorr_lag1, s_tgt.accel_autocorr_lag1, 0.5),
        _d(s_src.speed_lowfreq_ratio, s_tgt.speed_lowfreq_ratio, 0.3),
    ]

    # Tier 3: 全段风格
    feats += [
        _d(s_src.lane_entropy, s_tgt.lane_entropy, 1.0),
        _d(s_src.lane_change_rate, s_tgt.lane_change_rate, 0.5),
        _d(s_src.dominant_direction_ratio, s_tgt.dominant_direction_ratio, 1.0),
    ]
    ha = np.array(s_src.speed_accel_jerk_histogram)
    hb = np.array(s_tgt.speed_accel_jerk_histogram)
    feats.append(float(np.sum(np.minimum(ha, hb))) if len(ha) == len(hb) and len(ha) > 0 else 0.0)

    # Lane continuity
    lane_cont = 1.0 if t_src.dominant_lane == h_tgt.dominant_lane else (0.6 if abs(t_src.dominant_lane - h_tgt.dominant_lane) == 1 else 0.2)
    feats.append(lane_cont)

    return np.nan_to_num(np.array(feats, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def compute_rule_based_similarity(features: np.ndarray) -> float:
    """将边特征向量映射为 [0,1] 规则相似度（无监督参考）。"""
    k_sim = float(np.exp(-np.sqrt(np.mean(np.nan_to_num(features[0:9] ** 2, nan=1.0)))))
    # EDGE_FEATURE_NAMES: 9 个运动学 + 20 个行为 + 4 个风格 + 1 个车道特征。
    b_sim = float(np.exp(-np.sqrt(np.mean(np.nan_to_num(features[9:29] ** 2, nan=1.0)))))
    s_sim = float(np.exp(-np.sqrt(np.mean(np.nan_to_num(features[29:33] ** 2, nan=1.0)))))
    l_sim = features[-1]
    return 0.60 * k_sim + 0.25 * b_sim + 0.10 * s_sim + 0.05 * l_sim


def make_edge_similarity_details(features: np.ndarray) -> dict[str, float]:
    """把模型输入转为适合雷达图解释的 [0,1] 连续性分数。"""
    f = np.asarray(features, dtype=float)

    def sim(index: int, scale: float = 1.0) -> float:
        return float(np.clip(np.exp(-abs(f[index]) / max(scale, 1e-6)), 0.0, 1.0))

    behavior = float(np.exp(-np.sqrt(np.mean(np.square(f[9:29])))))
    return {
        "端点速度": sim(0, 15.0),
        "端点加速度": sim(1, 1.5),
        "端点jerk": sim(2, 2.0),
        "速度趋势": sim(3, 3.0),
        "加速度趋势": sim(4, 1.0),
        "位置外推": sim(5),
        "盲区均速": sim(6),
        "方向一致": float(np.clip(f[7], 0.0, 1.0)),
        "车道一致": float(np.clip(f[33], 0.0, 1.0)),
        "局部行为": float(np.clip(behavior, 0.0, 1.0)),
        "状态指纹": float(np.clip(f[32], 0.0, 1.0)),
    }


def _model_confidence(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """评估模型的分离度：AUC 的近似替代（正负样本均值差 / 总体标准差）。"""
    pos = probabilities[labels == 1]
    neg = probabilities[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    sep = float(abs(pos.mean() - neg.mean()))
    pooled_std = float(np.sqrt((pos.var() + neg.var()) / 2)) if len(pos) > 1 and len(neg) > 1 else 1.0
    return sep / max(pooled_std, 0.01)


@dataclass
class EdgeProbabilityScorer:
    """封装 sklearn 模型，供图构建阶段仅调用 ``score``。"""
    model: object
    confidence: float = 1.0
    blend_weight: float = 1.0

    def score(self, source: FragmentProfile, target: FragmentProfile, candidate: Candidate) -> float:
        row = make_edge_features(source, target, candidate).reshape(1, -1)
        ml_prob = float(self.model.predict_proba(row)[0, 1])
        if self.blend_weight >= 1.0:
            return ml_prob
        rule_sim = compute_rule_based_similarity(row[0])
        return self.blend_weight * ml_prob + (1 - self.blend_weight) * rule_sim


@dataclass
class AnchoredEdgeProbabilityScorer:
    """将通用评分器与真实车确认边训练出的特征锚点组合。

    锚点只学习“正确边特征 vs 同源/同目标困难负边”的差异，不按轨迹 ID
    强制连边，因此仍可泛化到其他车辆。
    """

    base_scorer: EdgeProbabilityScorer
    anchor_model: Pipeline
    anchor_weight: float = 0.40
    anchor_training_examples: int = 0
    anchor_positive_examples: int = 0

    @property
    def confidence(self) -> float:
        return self.base_scorer.confidence

    @property
    def blend_weight(self) -> float:
        return self.base_scorer.blend_weight

    def score(self, source: FragmentProfile, target: FragmentProfile, candidate: Candidate) -> float:
        features = make_edge_features(source, target, candidate).reshape(1, -1)
        anchor_probability = float(self.anchor_model.predict_proba(features)[0, 1])
        base_probability = float(self.base_scorer.score(source, target, candidate))
        return (
            (1.0 - self.anchor_weight) * base_probability
            + self.anchor_weight * anchor_probability
        )


def fit_confirmed_edge_anchor_scorer(
    base_scorer: EdgeProbabilityScorer,
    trajectories: Mapping[str, pd.DataFrame | FragmentProfile],
    confirmed_edges: list[tuple[str, str]],
    config: StitchingConfig,
    *,
    anchor_weight: float = 0.40,
) -> tuple[EdgeProbabilityScorer | AnchoredEdgeProbabilityScorer, dict]:
    """从真实确认边及其同源/同目标竞争边训练轻量监督锚点。"""
    profiles: dict[str, FragmentProfile] = {}
    for trajectory_id, trajectory in trajectories.items():
        try:
            profiles[str(trajectory_id)] = (
                trajectory if isinstance(trajectory, FragmentProfile)
                else extract_fragment_profile(trajectory, config)
            )
        except Exception:
            continue

    confirmed = {(str(source), str(target)) for source, target in confirmed_edges}
    examples: dict[tuple[str, str], tuple[np.ndarray, int]] = {}
    missing_edges: list[list[str]] = []
    for source_id, target_id in confirmed:
        if source_id not in profiles or target_id not in profiles:
            missing_edges.append([source_id, target_id])
            continue
        outgoing = filter_candidates_by_spatiotemporal(
            profiles[source_id], profiles, config,
        )
        positive_found = False
        for candidate in outgoing:
            if candidate.trajectory_id == source_id:
                continue
            key = (source_id, candidate.trajectory_id)
            label = int(key in confirmed)
            examples[key] = (
                make_edge_features(
                    profiles[source_id], profiles[candidate.trajectory_id], candidate,
                ),
                label,
            )
            positive_found = positive_found or bool(label)

        # 目标端的竞争入边是“互为最佳”最容易混淆的困难负样本。
        for incoming_id, incoming_profile in profiles.items():
            if incoming_id == target_id:
                continue
            candidates = filter_candidates_by_spatiotemporal(
                incoming_profile, [(target_id, profiles[target_id])], config,
            )
            if not candidates:
                continue
            key = (incoming_id, target_id)
            label = int(key in confirmed)
            examples[key] = (
                make_edge_features(incoming_profile, profiles[target_id], candidates[0]),
                label,
            )
            positive_found = positive_found or bool(label)
        if not positive_found:
            missing_edges.append([source_id, target_id])

    # 第一阶段在确认链末端停止，表示该节点没有“已确认的可靠后继”。将其
    # 当前可召回的后继作为困难负样本，让模型学习停止条件，而不是按 ID
    # 在建图阶段强制截断。
    confirmed_sources = {source for source, _ in confirmed}
    confirmed_targets = {target for _, target in confirmed}
    terminal_sources = confirmed_targets - confirmed_sources
    for terminal_id in terminal_sources:
        if terminal_id not in profiles:
            continue
        for candidate in filter_candidates_by_spatiotemporal(
            profiles[terminal_id], profiles, config,
        ):
            key = (terminal_id, candidate.trajectory_id)
            if candidate.trajectory_id == terminal_id or key in confirmed:
                continue
            examples[key] = (
                make_edge_features(
                    profiles[terminal_id], profiles[candidate.trajectory_id], candidate,
                ),
                0,
            )

    labels = np.asarray([label for _, label in examples.values()], dtype=int)
    report = {
        "enabled": False,
        "training_examples": int(len(labels)),
        "positive_examples": int(labels.sum()) if len(labels) else 0,
        "negative_examples": int((labels == 0).sum()) if len(labels) else 0,
        "missing_edges": missing_edges,
        "anchor_weight": float(anchor_weight),
        "terminal_sources": sorted(terminal_sources),
    }
    if not len(labels) or len(set(labels.tolist())) < 2 or missing_edges:
        return base_scorer, report

    features = np.vstack([feature for feature, _ in examples.values()])
    anchor_model = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2_000, class_weight="balanced", C=0.2, random_state=42,
        )),
    ])
    anchor_model.fit(features, labels)
    report["enabled"] = True
    anchored_scorer = AnchoredEdgeProbabilityScorer(
        base_scorer=base_scorer,
        anchor_model=anchor_model,
        anchor_weight=float(anchor_weight),
        anchor_training_examples=int(len(labels)),
        anchor_positive_examples=int(labels.sum()),
    )

    confirmed_scores: list[float] = []
    terminal_negative_scores: list[float] = []
    for source_id, target_id in confirmed:
        candidates = filter_candidates_by_spatiotemporal(
            profiles[source_id], [(target_id, profiles[target_id])], config,
        )
        if candidates:
            confirmed_scores.append(anchored_scorer.score(
                profiles[source_id], profiles[target_id], candidates[0],
            ))
    for terminal_id in terminal_sources:
        for candidate in filter_candidates_by_spatiotemporal(
            profiles[terminal_id], profiles, config,
        ):
            if candidate.trajectory_id == terminal_id:
                continue
            terminal_negative_scores.append(anchored_scorer.score(
                profiles[terminal_id], profiles[candidate.trajectory_id], candidate,
            ))
    minimum_confirmed_score = min(confirmed_scores) if confirmed_scores else None
    maximum_terminal_score = max(terminal_negative_scores) if terminal_negative_scores else None
    recommended_threshold = None
    if (
        minimum_confirmed_score is not None
        and maximum_terminal_score is not None
        and minimum_confirmed_score > maximum_terminal_score
    ):
        recommended_threshold = (minimum_confirmed_score + maximum_terminal_score) / 2.0
    report.update({
        "minimum_confirmed_score": minimum_confirmed_score,
        "maximum_terminal_negative_score": maximum_terminal_score,
        "recommended_threshold": recommended_threshold,
    })
    return anchored_scorer, report


def fit_edge_probability_scorer(
    fragments: Mapping[str, pd.DataFrame | FragmentProfile],
    owner_by_fragment: Mapping[str, str],
    config: StitchingConfig = StitchingConfig(),
    random_seed: int = 42,
    min_confidence: float = 0.5,
    validation_ratio: float = 0.20,
) -> tuple[EdgeProbabilityScorer, float, pd.DataFrame]:
    """按原始轨迹分组训练；模型只拟合训练组，阈值只使用验证组。"""
    profiles: dict[str, FragmentProfile] = {}
    for fid, traj in fragments.items():
        if isinstance(traj, FragmentProfile):
            profiles[fid] = traj
        else:
            profiles[fid] = extract_fragment_profile(traj, config)

    mining_config = replace(
        config,
        max_gap_seconds=max(config.max_gap_seconds, 60.0),
        # 样本挖掘比推理漏斗更宽，保证独立验证组中同时存在正、负边；
        # 真正推理仍使用用户配置的严格物理约束。
        max_gap_distance_m=max(config.max_gap_distance_m, 100_000.0),
        min_gap_speed_kmh=0.0, max_gap_speed_kmh=1_000.0,
        allowed_lane_delta=3,
    )
    rng = np.random.default_rng(random_seed)
    owners = np.array(sorted(set(owner_by_fragment.values())), dtype=object)
    rng.shuffle(owners)
    if len(owners) >= 2:
        minimum_validation = 2 if len(owners) >= 4 else 1
        validation_count = min(
            max(minimum_validation, int(round(len(owners) * validation_ratio))),
            len(owners) - 2 if len(owners) >= 4 else len(owners) - 1,
        )
    else:
        validation_count = 0
    validation_owners = set(owners[:validation_count])
    training_owners = set(owners[validation_count:])

    train_rows: list[np.ndarray] = []
    train_labels: list[int] = []
    validation_rows: list[np.ndarray] = []
    validation_labels: list[int] = []
    for source_id in fragments:
        src_prof = profiles[source_id]
        for candidate in filter_candidates_by_spatiotemporal(src_prof, profiles, mining_config):
            if candidate.trajectory_id == source_id:
                continue
            source_owner = owner_by_fragment[source_id]
            target_owner = owner_by_fragment[candidate.trajectory_id]
            feature = make_edge_features(src_prof, profiles[candidate.trajectory_id], candidate)
            label = int(source_owner == target_owner)
            if source_owner in training_owners and target_owner in training_owners:
                train_rows.append(feature)
                train_labels.append(label)
            elif source_owner in validation_owners and target_owner in validation_owners:
                validation_rows.append(feature)
                validation_labels.append(label)

    if (not train_rows or len(set(train_labels)) < 2 or
            not validation_rows or len(set(validation_labels)) < 2):
        # 没有训练数据时，退回纯规则评分
        fallback_threshold = 0.35
        n_features = len(EDGE_FEATURE_NAMES)
        dummy_model = Pipeline([("scale", StandardScaler()), ("classifier", LogisticRegression(max_iter=1))])
        dummy_model.fit(np.zeros((2, n_features)), [0, 1])
        report = pd.DataFrame({
            "label": [0, 1], "probability": [0.0, 1.0],
            "split": ["fallback", "fallback"],
        })
        return EdgeProbabilityScorer(dummy_model, confidence=0.0, blend_weight=0.0), fallback_threshold, report

    x_train_all = np.vstack(train_rows)
    y_train_all = np.asarray(train_labels, dtype=int)
    x_validation = np.vstack(validation_rows)
    y_validation = np.asarray(validation_labels, dtype=int)
    pos_idx = np.flatnonzero(y_train_all == 1)
    neg_idx = np.flatnonzero(y_train_all == 0)
    kept_neg = rng.choice(neg_idx, size=min(len(neg_idx), len(pos_idx) * 4), replace=False)
    kept = np.r_[pos_idx, kept_neg]
    x_train, y_train = x_train_all[kept], y_train_all[kept]

    base_model = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1_000, class_weight="balanced", random_state=random_seed)),
    ])
    minimum_class_count = int(min(np.bincount(y_train)))
    if minimum_class_count >= 3:
        model = CalibratedClassifierCV(
            estimator=base_model, method="sigmoid",
            cv=min(5, minimum_class_count),
        )
    else:
        model = base_model
    model.fit(x_train, y_train)
    train_ml_probabilities = model.predict_proba(x_train_all)[:, 1]
    validation_ml_probabilities = model.predict_proba(x_validation)[:, 1]
    confidence = _model_confidence(validation_ml_probabilities, y_validation)

    # 分离度不是准确率。验证边数量/类别不足时保留更多规则相似度，且即使
    # 样本充分也不让 ML 完全关闭物理与行为规则保护。
    validation_class_support = min(
        int((y_validation == 0).sum()), int((y_validation == 1).sum()),
    )
    reliability = min(validation_class_support / 10.0, 1.0)
    separation_quality = confidence / (confidence + 1.0)
    blend_weight = float(0.50 + 0.40 * reliability * separation_quality)
    train_rule_probabilities = np.asarray([
        compute_rule_based_similarity(row) for row in x_train_all
    ])
    validation_rule_probabilities = np.asarray([
        compute_rule_based_similarity(row) for row in x_validation
    ])
    train_probabilities = (
        blend_weight * train_ml_probabilities
        + (1 - blend_weight) * train_rule_probabilities
    )
    validation_probabilities = (
        blend_weight * validation_ml_probabilities
        + (1 - blend_weight) * validation_rule_probabilities
    )

    # F1 阈值调优
    thresholds = np.linspace(0.05, 0.95, 181)
    f1_scores = np.array([
        2 * ((validation_probabilities >= t) & (y_validation == 1)).sum() /
        max(2 * ((validation_probabilities >= t) & (y_validation == 1)).sum() +
            ((validation_probabilities >= t) & (y_validation == 0)).sum() +
            ((validation_probabilities < t) & (y_validation == 1)).sum(), 1)
        for t in thresholds
    ])
    best_threshold = float(thresholds[int(np.argmax(f1_scores))])

    report = pd.concat([
        pd.DataFrame({"label": y_train_all, "probability": train_probabilities, "split": "train"}),
        pd.DataFrame({"label": y_validation, "probability": validation_probabilities, "split": "validation"}),
    ], ignore_index=True)
    report.attrs["training_owner_count"] = len(training_owners)
    report.attrs["validation_owner_count"] = len(validation_owners)
    report.attrs["validation_positive_count"] = int((y_validation == 1).sum())
    report.attrs["validation_negative_count"] = int((y_validation == 0).sum())
    report.attrs["probability_calibrated"] = minimum_class_count >= 3
    return EdgeProbabilityScorer(model, confidence=confidence, blend_weight=blend_weight), best_threshold, report
