"""高速公路轨迹碎片的运动学漏斗与全局图优化拼接。
分层特征体系：断点连续性(55-70%) + 局部行为(20-35%) + 全段风格(10-15%)。
三档案表示：head_profile / tail_profile / style_profile，支持长链迭代合并。
"""

from __future__ import annotations

from dataclasses import dataclass
from bisect import bisect_left, bisect_right
from typing import Callable, Iterable, Mapping, NamedTuple

import networkx as nx
import numpy as np
import pandas as pd


class TrajectorySchemaError(ValueError):
    """轨迹缺少必要字段或无法形成有效时序时抛出。"""


@dataclass(frozen=True)
class StitchingConfig:
    """拼接物理约束、分层特征权重与数据单位配置。"""
    min_gap_seconds: float = 0.05
    max_gap_seconds: float = 30.0
    min_gap_distance_m: float = 1.0
    max_gap_distance_m: float = 1_500.0
    min_gap_speed_kmh: float = 0.0
    max_gap_speed_kmh: float = 200.0
    position_unit_in_meters: float = 1.0
    speed_to_kmh: float = 3.6
    allowed_lane_delta: int = 1
    profile_window_seconds: float = 8.0
    behavior_window_seconds: float = 30.0
    weight_kinematics: float = 0.60
    weight_behavior: float = 0.25
    weight_style: float = 0.10
    weight_lane: float = 0.05
    # 旧权重字段名（兼容）
    style_weight: float = 0.45
    endpoint_weight: float = 0.45
    lane_weight: float = 0.10
    # 候选生成策略：strict 保留历史行为；relaxed 仅把明显不可能的连接硬排除。
    candidate_policy: str = "strict"
    max_time_overlap_seconds: float = 0.0
    short_gap_uncertainty_seconds: float = 1.0
    require_direction_match: bool = True
    # relaxed 模式不以车道差和最小空间间隔作硬门槛，但仍保留物理速度上限。
    # 默认关闭低速硬否决：拥堵或漏检可能产生很低的缺口平均速度，应交给
    # 相似度和歧义拒绝处理。仅在明确需要时才配置大于 0 的物理下限。
    relaxed_hard_min_speed_kmh: float = 0.0
    relaxed_hard_max_speed_kmh: float = 240.0
    # 拒绝拼接：最高分不够突出时保留单轨迹，避免为了形成长链而强拼。
    min_similarity_margin: float = 0.0
    require_mutual_best: bool = False
    max_successors_per_node: int = 0
    # 只有明确人工确认的车牌冲突才硬否决；自动推断标注只用于诊断。
    reject_confirmed_plate_conflicts: bool = True


@dataclass(frozen=True)
class HeadProfile:
    """开头 profile_window_seconds 的运动状态与统计。"""
    speed_mean_kmh: float
    speed_std_kmh: float
    speed_trend_kmhps: float
    acceleration_mean_mps2: float
    acceleration_std_mps2: float
    acceleration_trend_mps3: float
    jerk_mean_mps3: float
    jerk_std_mps3: float
    start_position_m: float
    end_position_m: float
    start_time_ms: float
    end_time_ms: float
    dominant_lane: int
    direction: int


@dataclass(frozen=True)
class TailProfile:
    """结尾 profile_window_seconds 的运动状态与统计。"""
    speed_mean_kmh: float
    speed_std_kmh: float
    speed_trend_kmhps: float
    acceleration_mean_mps2: float
    acceleration_std_mps2: float
    acceleration_trend_mps3: float
    jerk_mean_mps3: float
    jerk_std_mps3: float
    start_position_m: float
    end_position_m: float
    start_time_ms: float
    end_time_ms: float
    dominant_lane: int
    direction: int


@dataclass(frozen=True)
class StyleProfile:
    """全段或固定窗聚合的稳定特征，侧重驾驶行为指纹。"""
    speed_p10_kmh: float
    speed_p25_kmh: float
    speed_p50_kmh: float
    speed_p75_kmh: float
    speed_p90_kmh: float
    speed_cv: float
    acceleration_p50_mps2: float
    acceleration_std_mps2: float
    jerk_p10_mps3: float
    jerk_p25_mps3: float
    jerk_p50_mps3: float
    jerk_p75_mps3: float
    jerk_p90_mps3: float
    jerk_std_mps3: float
    stop_go_ratio: float
    constant_speed_ratio: float
    following_congestion_ratio: float
    speed_autocorr_lag1: float
    accel_autocorr_lag1: float
    speed_lowfreq_ratio: float
    lane_entropy: float
    lane_change_rate: float
    dominant_direction_ratio: float
    n_samples: int
    # 速度—加速度—jerk 3D 直方图（摊平为 1D，4×4×4 = 64 bins）
    speed_accel_jerk_histogram: tuple[float, ...] = ()


@dataclass(frozen=True)
class FragmentProfile:
    """1 个碎片的完整三档案表示。"""
    head: HeadProfile
    tail: TailProfile
    style: StyleProfile
    length_m: float
    total_duration_s: float


class Candidate(NamedTuple):
    trajectory_id: str
    gap_seconds: float
    gap_distance_m: float
    gap_speed_kmh: float


# ─── 内部工具 ─────────────────────────────────────────────

def _clean_trajectory(traj_df: pd.DataFrame) -> pd.DataFrame:
    required = {"TIME", "Speed", "Tpointno", "Wayno"}
    missing = required.difference(traj_df.columns)
    if missing:
        raise TrajectorySchemaError(f"轨迹缺少字段: {sorted(missing)}")
    frame = traj_df.loc[:, ["TIME", "Speed", "Tpointno", "Wayno"]].copy()
    if "Direct" in traj_df.columns:
        frame["Direct"] = pd.to_numeric(traj_df["Direct"], errors="coerce")
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
    frame = frame.sort_values("TIME").drop_duplicates("TIME", keep="last")
    if len(frame) < 2:
        raise TrajectorySchemaError("轨迹至少需要两个有效且时间不同的采样点")
    return frame


def _derive_arrays(frame: pd.DataFrame, config: StitchingConfig):
    time_s = frame["TIME"].to_numpy(dtype=float) / 1000.0
    speed_kmh = frame["Speed"].to_numpy(dtype=float) * config.speed_to_kmh
    positions_m = frame["Tpointno"].to_numpy(dtype=float) * config.position_unit_in_meters
    lanes = frame["Wayno"].to_numpy(dtype=int)
    if "Direct" in frame.columns:
        directs = frame["Direct"].to_numpy(dtype=int)
    else:
        directs = np.zeros(len(frame), dtype=int)
    delta_time_s = np.diff(time_s)
    delta_speed_mps = np.diff(speed_kmh) / 3.6
    valid_delta = delta_time_s > 0
    accelerations = np.divide(
        delta_speed_mps[valid_delta], delta_time_s[valid_delta],
        out=np.zeros(valid_delta.sum(), dtype=float), where=delta_time_s[valid_delta] > 0,
    )
    accel_time_s = time_s[1:][valid_delta]
    return time_s, speed_kmh, positions_m, lanes, directs, accelerations, accel_time_s


def _profile_window_mask(
    time_s: np.ndarray, ref_time: float, window_s: float, mode: str = "head"
) -> np.ndarray:
    if mode == "head":
        return time_s <= ref_time + window_s
    return time_s >= ref_time - window_s


def _extract_head(time_s, speed_kmh, positions_m, lanes, directs, accelerations, accel_time_s, config):
    end_t = time_s[0] + config.profile_window_seconds
    mask = time_s <= end_t
    if mask.sum() < 2:
        idx = min(3, len(time_s))
        mask = np.zeros(len(time_s), dtype=bool)
        mask[:idx] = True
    return _build_head_profile(time_s, speed_kmh, positions_m, lanes, directs, accelerations, accel_time_s, mask)


def _extract_tail(time_s, speed_kmh, positions_m, lanes, directs, accelerations, accel_time_s, config):
    start_t = time_s[-1] - config.profile_window_seconds
    mask = time_s >= start_t
    if mask.sum() < 2:
        idx = max(0, len(time_s) - 3)
        mask = np.zeros(len(time_s), dtype=bool)
        mask[idx:] = True
    return _build_tail_profile(time_s, speed_kmh, positions_m, lanes, directs, accelerations, accel_time_s, mask)


def _build_head_profile(time_s, speed_kmh, positions_m, lanes, directs, accelerations, accel_time_s, mask):
    s = speed_kmh[mask]
    t = time_s[mask]
    speed_trend = float(np.polyfit(t - t[0], s, 1)[0]) if len(t) >= 2 else 0.0
    speed_trend = np.nan_to_num(speed_trend, nan=0.0, posinf=0.0, neginf=0.0)
    accel_mask = (accel_time_s >= t[0]) & (accel_time_s <= t[-1]) if len(t) else np.zeros(len(accelerations), dtype=bool)
    a = accelerations[accel_mask] if accel_mask.any() else np.array([0.0])
    if len(a) >= 2:
        a_t = accel_time_s[accel_mask]
        accel_trend = float(np.polyfit(a_t - a_t[0], a, 1)[0])
        accel_trend = np.nan_to_num(accel_trend, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        accel_trend = 0.0
    dt_accel = np.diff(accel_time_s[accel_mask]) if accel_mask.sum() > 1 else np.array([1.0])
    dt_accel = np.where(dt_accel > 0, dt_accel, 1.0)
    jerk = np.diff(a) / dt_accel if len(a) > 1 and len(dt_accel) > 0 else np.array([])
    jerk = np.nan_to_num(jerk, nan=0.0, posinf=0.0, neginf=0.0)
    lane_vals, lane_counts = np.unique(lanes[mask], return_counts=True)
    dominant_lane = int(lane_vals[np.argmax(lane_counts)]) if len(lane_counts) else 0
    dir_vals, dir_counts = np.unique(directs[mask], return_counts=True)
    direction = int(dir_vals[np.argmax(dir_counts)]) if len(dir_counts) else 0

    def _safe(v, fallback=0.0):
        v = np.nan_to_num(float(v), nan=fallback, posinf=fallback, neginf=fallback)
        return float(v)

    return HeadProfile(
        speed_mean_kmh=_safe(np.mean(s)),
        speed_std_kmh=_safe(np.std(s)) if len(s) > 1 else 0.0,
        speed_trend_kmhps=speed_trend,
        acceleration_mean_mps2=_safe(np.mean(a)) if len(a) else 0.0,
        acceleration_std_mps2=_safe(np.std(a)) if len(a) > 1 else 0.0,
        acceleration_trend_mps3=_safe(accel_trend),
        jerk_mean_mps3=_safe(np.mean(jerk)) if len(jerk) else 0.0,
        jerk_std_mps3=_safe(np.std(jerk)) if len(jerk) > 1 else 0.0,
        start_position_m=float(positions_m[mask][0]),
        end_position_m=float(positions_m[mask][-1]),
        start_time_ms=float(t[0] * 1000),
        end_time_ms=float(t[-1] * 1000),
        dominant_lane=dominant_lane,
        direction=direction,
    )


def _build_tail_profile(time_s, speed_kmh, positions_m, lanes, directs, accelerations, accel_time_s, mask):
    s = speed_kmh[mask]
    t = time_s[mask]
    speed_trend = float(np.polyfit(t - t[0], s, 1)[0]) if len(t) >= 2 else 0.0
    speed_trend = np.nan_to_num(speed_trend, nan=0.0, posinf=0.0, neginf=0.0)
    accel_mask = (accel_time_s >= t[0]) & (accel_time_s <= t[-1]) if len(t) else np.zeros(len(accelerations), dtype=bool)
    a = accelerations[accel_mask] if accel_mask.any() else np.array([0.0])
    if len(a) >= 2:
        a_t = accel_time_s[accel_mask]
        accel_trend = float(np.polyfit(a_t - a_t[0], a, 1)[0])
        accel_trend = np.nan_to_num(accel_trend, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        accel_trend = 0.0
    dt_accel = np.diff(accel_time_s[accel_mask]) if accel_mask.sum() > 1 else np.array([1.0])
    dt_accel = np.where(dt_accel > 0, dt_accel, 1.0)
    jerk = np.diff(a) / dt_accel if len(a) > 1 and len(dt_accel) > 0 else np.array([])
    jerk = np.nan_to_num(jerk, nan=0.0, posinf=0.0, neginf=0.0)
    lane_vals, lane_counts = np.unique(lanes[mask], return_counts=True)
    dominant_lane = int(lane_vals[np.argmax(lane_counts)]) if len(lane_counts) else 0
    dir_vals, dir_counts = np.unique(directs[mask], return_counts=True)
    direction = int(dir_vals[np.argmax(dir_counts)]) if len(dir_counts) else 0

    def _safe(v, fallback=0.0):
        v = np.nan_to_num(float(v), nan=fallback, posinf=fallback, neginf=fallback)
        return float(v)

    return TailProfile(
        speed_mean_kmh=_safe(np.mean(s)),
        speed_std_kmh=_safe(np.std(s)) if len(s) > 1 else 0.0,
        speed_trend_kmhps=speed_trend,
        acceleration_mean_mps2=_safe(np.mean(a)) if len(a) else 0.0,
        acceleration_std_mps2=_safe(np.std(a)) if len(a) > 1 else 0.0,
        acceleration_trend_mps3=_safe(accel_trend),
        jerk_mean_mps3=_safe(np.mean(jerk)) if len(jerk) else 0.0,
        jerk_std_mps3=_safe(np.std(jerk)) if len(jerk) > 1 else 0.0,
        start_position_m=float(positions_m[mask][0]),
        end_position_m=float(positions_m[mask][-1]),
        start_time_ms=float(t[0] * 1000),
        end_time_ms=float(t[-1] * 1000),
        dominant_lane=dominant_lane,
        direction=direction,
    )


def _extract_style(time_s, speed_kmh, lanes, directs, accelerations, accel_time_s, config):
    # 行为窗：min(behavior_window_seconds, 全段)
    bw = min(config.behavior_window_seconds, time_s[-1] - time_s[0]) if len(time_s) > 1 else config.behavior_window_seconds
    mid = time_s[0] + (time_s[-1] - time_s[0]) / 2
    mask = (time_s >= mid - bw / 2) & (time_s <= mid + bw / 2)
    if mask.sum() < 2:
        mask = np.ones(len(time_s), dtype=bool)
    s = speed_kmh[mask]
    t = time_s[mask]
    accel_mask = (accel_time_s >= t[0]) & (accel_time_s <= t[-1])
    a = accelerations[accel_mask] if accel_mask.any() else np.array([0.0])
    dt_accel = np.diff(accel_time_s[accel_mask]) if accel_mask.sum() > 1 else np.array([1.0])
    dt_accel = np.where(dt_accel > 0, dt_accel, 1.0)
    jerk = np.diff(a) / dt_accel if len(a) > 1 and len(dt_accel) > 0 else np.array([])
    jerk = np.nan_to_num(jerk, nan=0.0, posinf=0.0, neginf=0.0)

    def _quantiles(arr, qs):
        if len(arr) == 0:
            return tuple(0.0 for _ in qs)
        return tuple(float(np.quantile(arr, q)) for q in qs)

    speed_cv = float(np.std(s) / max(np.mean(s), 1e-6)) if len(s) > 1 else 0.0
    speed_cv = np.nan_to_num(speed_cv, nan=0.0, posinf=0.0, neginf=0.0)
    speed_acorr = 0.0
    if len(s) >= 4 and np.std(s) > 1e-6:
        with np.errstate(invalid='ignore', divide='ignore'):
            speed_acorr = float(pd.Series(s).autocorr(lag=1))
        speed_acorr = np.nan_to_num(speed_acorr, nan=0.0)
    accel_acorr = 0.0
    if len(a) >= 4 and np.std(a) > 1e-6:
        with np.errstate(invalid='ignore', divide='ignore'):
            accel_acorr = float(pd.Series(a).autocorr(lag=1))
        accel_acorr = np.nan_to_num(accel_acorr, nan=0.0)
    stop_go = float(np.mean(s < 10.0)) if len(s) else 0.0
    const_spd = float(np.mean(np.abs(a) < 0.5)) if len(a) else 0.0
    follow_cong = float(np.mean((s >= 10.0) & (s < 60.0))) if len(s) else 0.0

    # 频域低频能量比（前 20% 频段 / 总能量）
    speed_lowfreq_ratio = 0.0
    if len(s) >= 8:
        with np.errstate(invalid='ignore', divide='ignore'):
            fft_vals = np.abs(np.fft.rfft(s - np.mean(s)))
            total_energy = np.sum(fft_vals)
            if total_energy > 1e-6:
                n_low = max(1, len(fft_vals) // 5)
                low_energy = np.sum(fft_vals[:n_low])
                speed_lowfreq_ratio = float(low_energy / total_energy)
                speed_lowfreq_ratio = np.nan_to_num(speed_lowfreq_ratio, nan=0.0, posinf=0.0, neginf=0.0)

    lane_vals, lane_counts = np.unique(lanes, return_counts=True)
    lane_prob = lane_counts / max(lane_counts.sum(), 1)
    lane_entropy = float(-(lane_prob * np.log(lane_prob.clip(1e-10))).sum()) if len(lane_prob) else 0.0
    lane_changes = np.sum(lanes[1:] != lanes[:-1]) / max(time_s[-1] - time_s[0], 1.0)

    dir_vals, dir_counts = np.unique(directs, return_counts=True)
    direction = int(dir_vals[np.argmax(dir_counts)]) if len(dir_counts) else 0
    main_dir_ratio = float(dir_counts[np.argmax(dir_counts)] / max(dir_counts.sum(), 1)) if len(dir_counts) else 0.0

    # 速度—加速度—jerk 3D 直方图 4×4×4 = 64 bins
    common_len = min(len(s), len(a), len(jerk)) if len(jerk) > 0 else 0
    if common_len >= 4:
        s_bins = np.linspace(0, 140, 5)
        a_bins = np.linspace(-5, 5, 5)
        j_bins = np.linspace(-5, 5, 5)
        s3 = s[:common_len]
        a3 = a[:common_len]
        j3 = jerk[:common_len]
        hist_3d, _ = np.histogramdd(np.column_stack([s3, a3, j3]), bins=[s_bins, a_bins, j_bins])
        hist_flat = tuple((hist_3d / max(hist_3d.sum(), 1)).flatten().tolist())
    else:
        hist_flat = tuple([0.0] * 64)

    return StyleProfile(
        speed_p10_kmh=float(np.quantile(s, 0.10)) if len(s) else 0.0,
        speed_p25_kmh=float(np.quantile(s, 0.25)) if len(s) else 0.0,
        speed_p50_kmh=float(np.median(s)) if len(s) else 0.0,
        speed_p75_kmh=float(np.quantile(s, 0.75)) if len(s) else 0.0,
        speed_p90_kmh=float(np.quantile(s, 0.90)) if len(s) else 0.0,
        speed_cv=speed_cv,
        acceleration_p50_mps2=float(np.median(a)) if len(a) else 0.0,
        acceleration_std_mps2=float(np.std(a)) if len(a) > 1 else 0.0,
        jerk_p10_mps3=float(np.quantile(jerk, 0.10)) if len(jerk) else 0.0,
        jerk_p25_mps3=float(np.quantile(jerk, 0.25)) if len(jerk) else 0.0,
        jerk_p50_mps3=float(np.median(jerk)) if len(jerk) else 0.0,
        jerk_p75_mps3=float(np.quantile(jerk, 0.75)) if len(jerk) else 0.0,
        jerk_p90_mps3=float(np.quantile(jerk, 0.90)) if len(jerk) else 0.0,
        jerk_std_mps3=float(np.std(jerk)) if len(jerk) > 1 else 0.0,
        stop_go_ratio=stop_go,
        constant_speed_ratio=const_spd,
        following_congestion_ratio=follow_cong,
        speed_autocorr_lag1=speed_acorr,
        accel_autocorr_lag1=accel_acorr,
        speed_lowfreq_ratio=speed_lowfreq_ratio,
        lane_entropy=lane_entropy,
        lane_change_rate=float(lane_changes),
        dominant_direction_ratio=main_dir_ratio,
        n_samples=len(s),
        speed_accel_jerk_histogram=hist_flat,
    )


# ─── 公开 API ─────────────────────────────────────────────


def extract_fragment_profile(
    traj_df: pd.DataFrame, config: StitchingConfig = StitchingConfig()
) -> FragmentProfile:
    """提取碎片的三档案表示：head / tail / style。"""
    frame = _clean_trajectory(traj_df)
    arrays = _derive_arrays(frame, config)
    time_s, speed_kmh, positions_m, lanes, directs, accelerations, accel_time_s = arrays
    head = _extract_head(time_s, speed_kmh, positions_m, lanes, directs, accelerations, accel_time_s, config)
    tail = _extract_tail(time_s, speed_kmh, positions_m, lanes, directs, accelerations, accel_time_s, config)
    style = _extract_style(time_s, speed_kmh, lanes, directs, accelerations, accel_time_s, config)
    length_m = float(abs(positions_m[-1] - positions_m[0]))
    total_duration_s = float(time_s[-1] - time_s[0]) if len(time_s) > 1 else 0.0
    return FragmentProfile(head=HeadProfile(**{f.name: getattr(head, f.name) for f in head.__dataclass_fields__.values()}),
                           tail=TailProfile(**{f.name: getattr(tail, f.name) for f in tail.__dataclass_fields__.values()}),
                           style=StyleProfile(**{f.name: getattr(style, f.name) for f in style.__dataclass_fields__.values()}),
                           length_m=length_m, total_duration_s=total_duration_s)


def compute_breakpoint_continuity(
    tail: TailProfile, head: HeadProfile, candidate: Candidate
) -> float:
    """A.tail → B.head 断点运动学连续性评分 [0,1]，越高越连续。

    用 A 末端的速度和加速度外推至 B 起点计算预测残差。
    加速度趋势差替代加速度标准差差，突出趋势变化方向的一致性。
    """
    dspeed = abs(tail.speed_mean_kmh - head.speed_mean_kmh)
    daccel = abs(tail.acceleration_mean_mps2 - head.acceleration_mean_mps2)
    djerk = abs(tail.jerk_mean_mps3 - head.jerk_mean_mps3)
    dtrend = abs(tail.speed_trend_kmhps - head.speed_trend_kmhps)
    daccel_trend = abs(tail.acceleration_trend_mps3 - head.acceleration_trend_mps3)
    gap = abs(candidate.gap_seconds)
    # 用 A 末端速度 + 加速度外推至 B 起点（二阶）
    v_mps = tail.speed_mean_kmh / 3.6
    a_mps2 = tail.acceleration_mean_mps2
    pos_pred = tail.end_position_m + v_mps * gap + 0.5 * a_mps2 * gap ** 2
    pos_residual = abs(head.start_position_m - pos_pred) / max(candidate.gap_distance_m, 1.0)
    # 盲区平均速度 = gap_distance / gap_time，与其和两端平均速度的偏差
    blind_v = candidate.gap_speed_kmh
    endpoint_v_avg = (tail.speed_mean_kmh + head.speed_mean_kmh) / 2
    blind_consistency = abs(blind_v - endpoint_v_avg) / max(endpoint_v_avg, 10.0)
    dir_ok = 1.0 if tail.direction == head.direction else 0.0
    lane_ok = 1.0 if tail.dominant_lane == head.dominant_lane else 0.0

    errors = np.array([dspeed / 20.0, daccel / 2.0, djerk / 2.0, dtrend / 3.0,
                       daccel_trend / 2.0, pos_residual / 2.0, blind_consistency,
                       1.0 - dir_ok, 1.0 - lane_ok])
    errors = np.nan_to_num(errors, nan=1.0, posinf=1.0, neginf=1.0)
    return float(np.exp(-np.sqrt(np.mean(errors ** 2))))


def compute_behavior_similarity(a: StyleProfile, b: StyleProfile) -> float:
    """局部行为形态相似度 [0,1]。

    速度分位数、加速度中位/std、jerk 全分位数、急加减速/匀速/跟驰比例、
    自相关、频域低频能量比。
    """
    deltas = np.array([
        a.speed_p10_kmh - b.speed_p10_kmh,
        a.speed_p25_kmh - b.speed_p25_kmh,
        a.speed_p50_kmh - b.speed_p50_kmh,
        a.speed_p75_kmh - b.speed_p75_kmh,
        a.speed_p90_kmh - b.speed_p90_kmh,
        a.speed_cv - b.speed_cv,
        a.acceleration_p50_mps2 - b.acceleration_p50_mps2,
        a.acceleration_std_mps2 - b.acceleration_std_mps2,
        a.jerk_p10_mps3 - b.jerk_p10_mps3,
        a.jerk_p25_mps3 - b.jerk_p25_mps3,
        a.jerk_p50_mps3 - b.jerk_p50_mps3,
        a.jerk_p75_mps3 - b.jerk_p75_mps3,
        a.jerk_p90_mps3 - b.jerk_p90_mps3,
        a.jerk_std_mps3 - b.jerk_std_mps3,
        a.stop_go_ratio - b.stop_go_ratio,
        a.constant_speed_ratio - b.constant_speed_ratio,
        a.following_congestion_ratio - b.following_congestion_ratio,
        a.speed_autocorr_lag1 - b.speed_autocorr_lag1,
        a.accel_autocorr_lag1 - b.accel_autocorr_lag1,
        a.speed_lowfreq_ratio - b.speed_lowfreq_ratio,
    ]) / np.array([
        15., 15., 15., 15., 15., 0.5,
        1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        0.3, 0.3, 0.3,
        0.5, 0.5,
        0.3,
    ])
    deltas = np.nan_to_num(deltas, nan=1.0, posinf=1.0, neginf=1.0)
    return float(np.exp(-np.sqrt(np.mean(deltas ** 2))))


def compute_style_similarity(a: StyleProfile, b: StyleProfile) -> float:
    """全段弱特征相似度 [0,1]。

    车道分布熵、变道率、主方向占比、速度-加速度-jerk 3D 直方图交并比。
    仅用于候选均合理时的区分，权重 0.10。
    """
    dlane = abs(a.lane_entropy - b.lane_entropy) / max(max(a.lane_entropy, b.lane_entropy), 0.5)
    dlane_rate = abs(a.lane_change_rate - b.lane_change_rate) / 0.5
    ddir = abs(a.dominant_direction_ratio - b.dominant_direction_ratio)
    ha = np.array(a.speed_accel_jerk_histogram)
    hb = np.array(b.speed_accel_jerk_histogram)
    hist_sim = float(np.sum(np.minimum(ha, hb))) if len(ha) == len(hb) and len(ha) > 0 else 0.0
    errors = np.array([dlane, dlane_rate, ddir, 1.0 - hist_sim])
    errors = np.nan_to_num(errors, nan=0.5, posinf=0.5, neginf=0.5)
    return float(0.5 * np.exp(-np.sqrt(np.mean(errors ** 2))) + 0.5 * hist_sim)


def compute_lane_consistency(tail: TailProfile, head: HeadProfile) -> float:
    """车道/道路拓扑一致性 [0,1]。"""
    if tail.dominant_lane == head.dominant_lane:
        return 1.0
    if abs(tail.dominant_lane - head.dominant_lane) == 1:
        return 0.6
    return 0.2


def compute_edge_score(
    source: FragmentProfile, target: FragmentProfile, candidate: Candidate,
    config: StitchingConfig = StitchingConfig(),
) -> float:
    """综合三层特征的 [0,1] 边评分。"""
    k = compute_breakpoint_continuity(source.tail, target.head, candidate)
    b = compute_behavior_similarity(source.style, target.style)
    s = compute_style_similarity(source.style, target.style)
    l = compute_lane_consistency(source.tail, target.head)
    w = config.weight_kinematics + config.weight_behavior + config.weight_style + config.weight_lane
    if w == 0:
        raise ValueError("至少需要一个正的相似度权重")
    return float((config.weight_kinematics * k + config.weight_behavior * b + config.weight_style * s + config.weight_lane * l) / w)


def calculate_similarity(
    feat1: KinematicFeatures, traj2_or_feat2: pd.DataFrame | KinematicFeatures,
    config: StitchingConfig = StitchingConfig(),
) -> float:
    """旧 API 兼容：使用 KinematicFeatures 计算全段风格+端点的 [0,1] 相似度。"""
    from src.features_baseline import compute_baseline_vector
    from src.preprocess import points_to_features
    if isinstance(traj2_or_feat2, KinematicFeatures):
        feat2 = traj2_or_feat2
    else:
        df = traj2_or_feat2.copy()
        if "Scope" not in df.columns:
            df["Scope"] = df["Tpointno"].apply(lambda x: [float(x) - 5, float(x) + 5])
        pts = [row.to_dict() for _, row in df.iterrows()]
        feats, speeds = points_to_features(pts)
        baseline = compute_baseline_vector(pts, feats, speeds)
        feat2 = KinematicFeatures(
            mean_speed_kmh=float(baseline[0]), speed_std_kmh=float(baseline[1]),
            speed_p10_kmh=0.0, speed_p50_kmh=float(baseline[5]), speed_p90_kmh=0.0,
            acceleration_std_mps2=0.0, jerk_std_mps3=0.0,
            dominant_lane=int(baseline[14]) if len(baseline) > 14 else 0,
            dominant_lane_ratio=0.0, lane_entropy=0.0,
            start_speed_kmh=0.0, end_speed_kmh=0.0,
            start_acceleration_mps2=0.0, end_acceleration_mps2=0.0,
            start_speed_trend_kmhps=0.0, end_speed_trend_kmhps=0.0,
            start_time_ms=float(traj2_or_feat2["TIME"].iloc[0]) if len(traj2_or_feat2) else 0.0,
            end_time_ms=float(traj2_or_feat2["TIME"].iloc[-1]) if len(traj2_or_feat2) else 0.0,
            start_position_m=float(traj2_or_feat2["Tpointno"].iloc[0]) if len(traj2_or_feat2) else 0.0,
            end_position_m=float(traj2_or_feat2["Tpointno"].iloc[-1]) if len(traj2_or_feat2) else 0.0,
            length_m=0.0,
        )
    style_delta = np.array([
        feat1.mean_speed_kmh - feat2.mean_speed_kmh, feat1.speed_std_kmh - feat2.speed_std_kmh,
        feat1.speed_p10_kmh - feat2.speed_p10_kmh, feat1.speed_p50_kmh - feat2.speed_p50_kmh,
        feat1.speed_p90_kmh - feat2.speed_p90_kmh, feat1.acceleration_std_mps2 - feat2.acceleration_std_mps2,
        feat1.jerk_std_mps3 - feat2.jerk_std_mps3,
    ]) / np.array([15., 10., 15., 15., 15., 1.5, 1.5])
    endpoint_delta = np.array([
        feat1.end_speed_kmh - feat2.start_speed_kmh,
        feat1.end_acceleration_mps2 - feat2.start_acceleration_mps2,
        feat1.end_speed_trend_kmhps - feat2.start_speed_trend_kmhps,
    ]) / np.array([12., 1.5, 2.0])
    style_score = float(np.exp(-np.sqrt(np.mean(style_delta ** 2))))
    endpoint_score = float(np.exp(-np.sqrt(np.mean(endpoint_delta ** 2))))
    lane_score = float(np.exp(-abs(feat1.dominant_lane_ratio - feat2.dominant_lane_ratio) / .30))
    if feat1.dominant_lane != feat2.dominant_lane:
        lane_score *= .75
    weights_sum = config.style_weight + config.endpoint_weight + config.lane_weight
    if weights_sum == 0:
        raise ValueError("至少需要一个正的相似度权重")
    return float((config.style_weight * style_score + config.endpoint_weight * endpoint_score + config.lane_weight * lane_score) / weights_sum)


# ─── 旧 API 兼容 ──────────────────────────────────────────


@dataclass(frozen=True)
class KinematicFeatures:
    mean_speed_kmh: float
    speed_std_kmh: float
    speed_p10_kmh: float
    speed_p50_kmh: float
    speed_p90_kmh: float
    acceleration_std_mps2: float
    jerk_std_mps3: float
    dominant_lane: int
    dominant_lane_ratio: float
    lane_entropy: float
    start_speed_kmh: float
    end_speed_kmh: float
    start_acceleration_mps2: float
    end_acceleration_mps2: float
    start_speed_trend_kmhps: float
    end_speed_trend_kmhps: float
    start_time_ms: float
    end_time_ms: float
    start_position_m: float
    end_position_m: float
    length_m: float


def extract_kinematic_features(
    traj_df: pd.DataFrame, config: StitchingConfig = StitchingConfig()
) -> KinematicFeatures:
    """保留旧 API：从 FragmentProfile 提取 KinematicFeatures。"""
    profile = extract_fragment_profile(traj_df, config)
    return KinematicFeatures(
        mean_speed_kmh=profile.style.speed_p50_kmh,
        speed_std_kmh=float(np.std([profile.style.speed_p10_kmh, profile.style.speed_p50_kmh, profile.style.speed_p90_kmh])),
        speed_p10_kmh=profile.style.speed_p10_kmh,
        speed_p50_kmh=profile.style.speed_p50_kmh,
        speed_p90_kmh=profile.style.speed_p90_kmh,
        acceleration_std_mps2=profile.style.acceleration_std_mps2,
        jerk_std_mps3=profile.style.jerk_std_mps3,
        dominant_lane=profile.tail.dominant_lane,
        dominant_lane_ratio=profile.style.dominant_direction_ratio,
        lane_entropy=profile.style.lane_entropy,
        start_speed_kmh=profile.head.speed_mean_kmh,
        end_speed_kmh=profile.tail.speed_mean_kmh,
        start_acceleration_mps2=profile.head.acceleration_mean_mps2,
        end_acceleration_mps2=profile.tail.acceleration_mean_mps2,
        start_speed_trend_kmhps=profile.head.speed_trend_kmhps,
        end_speed_trend_kmhps=profile.tail.speed_trend_kmhps,
        start_time_ms=profile.head.start_time_ms,
        end_time_ms=profile.tail.end_time_ms,
        start_position_m=profile.head.start_position_m,
        end_position_m=profile.tail.end_position_m,
        length_m=profile.length_m,
    )


# ─── 拼接引擎 ─────────────────────────────────────────────


def filter_candidates_by_spatiotemporal(
    base_traj: pd.DataFrame | FragmentProfile,
    candidate_pool: Mapping[str, pd.DataFrame | FragmentProfile] | Iterable[tuple[str, pd.DataFrame | FragmentProfile]],
    config: StitchingConfig = StitchingConfig(),
    *,
    audit_rows: list[dict] | None = None,
    source_id: str | None = None,
) -> list[Candidate]:
    """生成物理可行候选，并可记录每项硬规则的漏斗结果。

    ``strict`` 完全保留历史硬筛选。``relaxed`` 只硬排除时间逆序/重叠、
    方向冲突和超物理极限速度；距离与车道信息留给相似度模型判断。
    """
    if config.candidate_policy not in {"strict", "relaxed"}:
        raise ValueError("candidate_policy 必须是 'strict' 或 'relaxed'")
    base = base_traj if isinstance(base_traj, FragmentProfile) else extract_fragment_profile(base_traj, config)
    candidates = candidate_pool.items() if isinstance(candidate_pool, Mapping) else candidate_pool
    accepted: list[Candidate] = []
    for trajectory_id, candidate_traj in candidates:
        row = {
            "source": str(source_id or ""), "target": str(trajectory_id),
            "policy": config.candidate_policy, "accepted": False, "reject_reason": "",
        }
        try:
            candidate = candidate_traj if isinstance(candidate_traj, FragmentProfile) else extract_fragment_profile(candidate_traj, config)
        except TrajectorySchemaError:
            row["reject_reason"] = "invalid_trajectory"
            if audit_rows is not None:
                audit_rows.append(row)
            continue
        gap_seconds = (candidate.head.start_time_ms - base.tail.end_time_ms) / 1000.0
        gap_distance_m = abs(candidate.head.start_position_m - base.tail.end_position_m)
        raw_gap_speed_kmh = gap_distance_m / max(gap_seconds, 0.05) * 3.6
        # 检测器切换边界可能有亚秒级重叠；此时“距离/极小时间”不是有效物理速度。
        # relaxed 模式改用两端速度均值作为中性特征，仍把重叠量写入诊断。
        if config.candidate_policy == "relaxed" and gap_seconds <= config.short_gap_uncertainty_seconds:
            gap_speed_kmh = (
                float(base.tail.speed_mean_kmh) + float(candidate.head.speed_mean_kmh)
            ) / 2.0
        else:
            gap_speed_kmh = raw_gap_speed_kmh
        row.update({
            "gap_seconds": float(gap_seconds), "gap_distance_m": float(gap_distance_m),
            "gap_speed_kmh": float(gap_speed_kmh),
            "raw_implied_speed_kmh": float(raw_gap_speed_kmh),
            "lane_delta": abs(candidate.head.dominant_lane - base.tail.dominant_lane),
            "direction_match": bool(candidate.head.direction == base.tail.direction),
        })
        reason = ""
        if config.candidate_policy == "strict":
            if not config.min_gap_seconds <= gap_seconds <= config.max_gap_seconds:
                reason = "time_window"
            elif row["lane_delta"] > config.allowed_lane_delta:
                reason = "lane_delta"
            elif not config.min_gap_distance_m <= gap_distance_m <= config.max_gap_distance_m:
                reason = "distance_window"
            elif not config.min_gap_speed_kmh <= gap_speed_kmh <= config.max_gap_speed_kmh:
                reason = "gap_speed"
        else:
            if gap_seconds < -config.max_time_overlap_seconds:
                reason = "time_overlap_or_reverse"
            elif gap_seconds > config.max_gap_seconds:
                reason = "hard_max_time"
            elif config.require_direction_match and not row["direction_match"]:
                reason = "direction_conflict"
            elif (gap_seconds > config.short_gap_uncertainty_seconds
                  and gap_speed_kmh < config.relaxed_hard_min_speed_kmh):
                reason = "physical_speed_floor"
            elif (gap_seconds > config.short_gap_uncertainty_seconds
                  and gap_speed_kmh > config.relaxed_hard_max_speed_kmh):
                reason = "physical_speed_limit"
        if reason:
            row["reject_reason"] = reason
            if audit_rows is not None:
                audit_rows.append(row)
            continue
        row["accepted"] = True
        row["reject_reason"] = "accepted"
        if audit_rows is not None:
            audit_rows.append(row)
        accepted.append(Candidate(str(trajectory_id), gap_seconds, gap_distance_m, gap_speed_kmh))
    return accepted


def merge_profiles(a: FragmentProfile, b: FragmentProfile, gap_seconds: float) -> FragmentProfile:
    """A → B 合并：保留 A.head、B.tail，style_profile 按样本量加权更新。"""
    head = a.head
    tail = b.tail
    na, nb = a.style.n_samples, b.style.n_samples
    total = na + nb
    if total == 0:
        total = 1
    w_a, w_b = na / total, nb / total

    def _weighted_avg(v_a: float, v_b: float) -> float:
        return w_a * v_a + w_b * v_b

    def _pick(a_val, b_val):
        return a_val if na >= nb else b_val

    hist_a = np.array(a.style.speed_accel_jerk_histogram) if a.style.speed_accel_jerk_histogram else np.zeros(64)
    hist_b = np.array(b.style.speed_accel_jerk_histogram) if b.style.speed_accel_jerk_histogram else np.zeros(64)
    if len(hist_a) != len(hist_b):
        hist_a = np.zeros(64)
        hist_b = np.zeros(64)
    merged_hist = ((hist_a * na + hist_b * nb) / max(total, 1)).tolist()

    style = StyleProfile(
        speed_p10_kmh=_pick(a.style.speed_p10_kmh, b.style.speed_p10_kmh),
        speed_p25_kmh=_pick(a.style.speed_p25_kmh, b.style.speed_p25_kmh),
        speed_p50_kmh=_weighted_avg(a.style.speed_p50_kmh, b.style.speed_p50_kmh),
        speed_p75_kmh=_pick(a.style.speed_p75_kmh, b.style.speed_p75_kmh),
        speed_p90_kmh=_pick(a.style.speed_p90_kmh, b.style.speed_p90_kmh),
        speed_cv=_weighted_avg(a.style.speed_cv, b.style.speed_cv),
        acceleration_p50_mps2=_weighted_avg(a.style.acceleration_p50_mps2, b.style.acceleration_p50_mps2),
        acceleration_std_mps2=_weighted_avg(a.style.acceleration_std_mps2, b.style.acceleration_std_mps2),
        jerk_p10_mps3=_pick(a.style.jerk_p10_mps3, b.style.jerk_p10_mps3),
        jerk_p25_mps3=_pick(a.style.jerk_p25_mps3, b.style.jerk_p25_mps3),
        jerk_p50_mps3=_weighted_avg(a.style.jerk_p50_mps3, b.style.jerk_p50_mps3),
        jerk_p75_mps3=_pick(a.style.jerk_p75_mps3, b.style.jerk_p75_mps3),
        jerk_p90_mps3=_pick(a.style.jerk_p90_mps3, b.style.jerk_p90_mps3),
        jerk_std_mps3=_weighted_avg(a.style.jerk_std_mps3, b.style.jerk_std_mps3),
        stop_go_ratio=_weighted_avg(a.style.stop_go_ratio, b.style.stop_go_ratio),
        constant_speed_ratio=_weighted_avg(a.style.constant_speed_ratio, b.style.constant_speed_ratio),
        following_congestion_ratio=_weighted_avg(a.style.following_congestion_ratio, b.style.following_congestion_ratio),
        speed_autocorr_lag1=_pick(a.style.speed_autocorr_lag1, b.style.speed_autocorr_lag1),
        accel_autocorr_lag1=_pick(a.style.accel_autocorr_lag1, b.style.accel_autocorr_lag1),
        speed_lowfreq_ratio=_weighted_avg(a.style.speed_lowfreq_ratio, b.style.speed_lowfreq_ratio),
        lane_entropy=_weighted_avg(a.style.lane_entropy, b.style.lane_entropy),
        lane_change_rate=_weighted_avg(a.style.lane_change_rate, b.style.lane_change_rate),
        dominant_direction_ratio=_weighted_avg(a.style.dominant_direction_ratio, b.style.dominant_direction_ratio),
        n_samples=total,
        speed_accel_jerk_histogram=tuple(merged_hist),
    )
    total_length = a.length_m + b.length_m
    total_duration = b.tail.end_time_ms - a.head.start_time_ms
    return FragmentProfile(head=head, tail=tail, style=style, length_m=total_length,
                           total_duration_s=total_duration / 1000.0)


def _default_edge_score(source: FragmentProfile, target: FragmentProfile, candidate: Candidate, config: StitchingConfig) -> float:
    return compute_edge_score(source, target, candidate, config)


def _hard_confirmed_plates(trajectory: pd.DataFrame | FragmentProfile) -> set[str]:
    """仅返回可作为硬约束的人工确认车牌，自动/推断事件不参与否决。"""
    if not isinstance(trajectory, pd.DataFrame):
        return set()
    plates: set[str] = set()
    for event in trajectory.attrs.get("checkpoint_events", []):
        level = str(event.get("validation_level", event.get("source", ""))).lower()
        plate = str(event.get("plate", "")).strip()
        if plate and level in {"manual", "human_confirmed", "confirmed"}:
            plates.add(plate)
    return plates


def find_global_stitch_paths(
    fragments: Mapping[str, pd.DataFrame | FragmentProfile],
    similarity_threshold: float,
    config: StitchingConfig = StitchingConfig(),
    edge_score: Callable[[FragmentProfile, FragmentProfile, Candidate], float] | None = None,
    edge_score_batch: Callable[
        [list[tuple[FragmentProfile, FragmentProfile, Candidate]]], list[float]
    ] | None = None,
    include_singletons: bool = False,
    *,
    return_diagnostics: bool = False,
) -> list[list[str]] | tuple[list[list[str]], dict]:
    """建立 DAG 并提取互不重叠的最优链。

    可选诊断结果记录候选漏斗、相似度排名和拒绝原因，用于定量区分
    “时空召回失败”和“相似度/全局选择失败”。
    """
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold 必须在 [0, 1] 内")
    profiles: dict[str, FragmentProfile] = {}
    valid_keys: dict[str, FragmentProfile | pd.DataFrame] = {}
    for tid, traj in fragments.items():
        try:
            if isinstance(traj, FragmentProfile):
                profiles[str(tid)] = traj
                valid_keys[str(tid)] = traj
            else:
                profiles[str(tid)] = extract_fragment_profile(traj, config)
                valid_keys[str(tid)] = traj
        except TrajectorySchemaError:
            continue

    graph = nx.DiGraph()
    graph.add_nodes_from(valid_keys)
    scorer = edge_score if edge_score else (lambda s, t, c: _default_edge_score(s, t, c, config))
    candidate_audit: list[dict] = []
    scored_edges: list[dict] = []
    pending_edges: list[tuple[str, Candidate, bool]] = []
    # 按起始时间建立索引，避免每个节点扫描全部轨迹的 O(n²) 候选生成。
    ordered_starts = sorted(
        (profile.head.start_time_ms, tid) for tid, profile in profiles.items()
    )
    start_times = [item[0] for item in ordered_starts]
    for base_id in valid_keys:
        base_prof = profiles[base_id]
        if config.candidate_policy == "relaxed":
            min_start = base_prof.tail.end_time_ms - config.max_time_overlap_seconds * 1000.0
        else:
            min_start = base_prof.tail.end_time_ms + config.min_gap_seconds * 1000.0
        max_start = base_prof.tail.end_time_ms + config.max_gap_seconds * 1000.0
        left = bisect_left(start_times, min_start)
        right = bisect_right(start_times, max_start)
        time_window_pool = [
            (tid, profiles[tid]) for _, tid in ordered_starts[left:right]
        ]
        candidates = filter_candidates_by_spatiotemporal(
            base_prof, time_window_pool, config,
            audit_rows=candidate_audit, source_id=base_id,
        )
        candidates = [candidate for candidate in candidates if candidate.trajectory_id != base_id]
        source_plates = _hard_confirmed_plates(valid_keys[base_id])
        for candidate in candidates:
            target_plates = _hard_confirmed_plates(valid_keys[candidate.trajectory_id])
            plate_conflict = bool(source_plates and target_plates and source_plates.isdisjoint(target_plates))
            pending_edges.append((base_id, candidate, plate_conflict))

    scoring_items = [
        (profiles[base_id], profiles[candidate.trajectory_id], candidate)
        for base_id, candidate, _ in pending_edges
    ]
    if edge_score_batch is not None and scoring_items:
        scores = edge_score_batch(scoring_items)
        if len(scores) != len(scoring_items):
            raise ValueError("edge_score_batch 返回数量与候选边数量不一致")
    else:
        scores = [scorer(source, target, candidate) for source, target, candidate in scoring_items]
    for (base_id, candidate, plate_conflict), score in zip(pending_edges, scores):
        scored_edges.append({
            "source": base_id, "target": candidate.trajectory_id,
            "similarity": float(score), "gap_seconds": float(candidate.gap_seconds),
            "gap_distance_m": float(candidate.gap_distance_m),
            "gap_speed_kmh": float(candidate.gap_speed_kmh),
            "plate_conflict": plate_conflict, "accepted": False, "reject_reason": "",
        })

    # 相似度拒绝和歧义拒绝在全局图优化之前执行，确保“单独保留”是合法答案。
    by_source: dict[str, list[dict]] = {}
    for row in scored_edges:
        by_source.setdefault(row["source"], []).append(row)
    for rows in by_source.values():
        rows.sort(key=lambda item: item["similarity"], reverse=True)
        for rank, row in enumerate(rows, start=1):
            row["source_rank"] = rank
            row["top_margin"] = (
                rows[0]["similarity"] - rows[1]["similarity"] if len(rows) > 1 else rows[0]["similarity"]
            )

    # 先完成源端资格审查，再在真正有资格进入图的边中计算目标端最佳入边。
    # 旧实现会让一条稍后因非 Top-k/领先幅度不足而被拒绝的边，仍然否决
    # 另一条合格边，导致全库互为最佳阶段被系统性清零。
    source_qualified: list[dict] = []
    selection_enabled = bool(
        config.min_similarity_margin > 0 or config.require_mutual_best
        or config.max_successors_per_node > 0
    )
    for row in scored_edges:
        if config.reject_confirmed_plate_conflicts and row["plate_conflict"]:
            row["reject_reason"] = "confirmed_plate_conflict"
        elif row["similarity"] < similarity_threshold:
            row["reject_reason"] = "below_similarity_threshold"
        elif selection_enabled and row["source_rank"] > max(config.max_successors_per_node, 1):
            row["reject_reason"] = "not_source_top_k"
        elif row["source_rank"] == 1 and row["top_margin"] < config.min_similarity_margin:
            row["reject_reason"] = "ambiguous_top_margin"
        else:
            source_qualified.append(row)

    best_incoming: dict[str, dict] = {}
    for row in source_qualified:
        previous = best_incoming.get(row["target"])
        if previous is None or row["similarity"] > previous["similarity"]:
            best_incoming[row["target"]] = row

    for row in source_qualified:
        if config.require_mutual_best and best_incoming.get(row["target"]) is not row:
            row["reject_reason"] = "not_mutual_best"
        else:
            row["accepted"] = True
            row["reject_reason"] = "accepted"
            # 边权只表达超过阈值的置信度，不再用目标轨迹长度放大弱连接。
            graph.add_edge(
                row["source"], row["target"],
                weight=max(row["similarity"] - similarity_threshold, 1e-9),
                similarity=row["similarity"], gap_speed_kmh=row["gap_speed_kmh"],
            )
    if not nx.is_directed_acyclic_graph(graph):
        raise RuntimeError("候选图不是 DAG；请检查时间戳或最小时间间隔配置")

    paths: list[list[str]] = []
    remaining = graph.copy()
    while remaining.number_of_edges() > 0:
        # 孤立但较长的轨迹不能抢占“最长路径”，否则会提前终止并漏掉合法拼接边。
        connected_nodes = [node for node in remaining if remaining.degree(node) > 0]
        weighted_graph = remaining.subgraph(connected_nodes).copy()
        source_node = "__stitching_virtual_source__"
        weighted_graph.add_node(source_node)
        weighted_graph.add_weighted_edges_from(
            (source_node, node, profiles[str(node)].length_m)
            for node in connected_nodes
        )
        path = nx.algorithms.dag_longest_path(weighted_graph, weight="weight")
        path = [node for node in path if node != source_node]
        if len(path) < 2:
            remaining.remove_nodes_from(path)
            continue
        paths.append([str(node) for node in path])
        remaining.remove_nodes_from(path)
    if include_singletons:
        used = {node for path in paths for node in path}
        singletons = sorted(
            (node for node in valid_keys if node not in used),
            key=lambda node: profiles[node].head.start_time_ms,
        )
        paths.extend([[str(node)] for node in singletons])
    if not return_diagnostics:
        return paths
    reason_counts: dict[str, int] = {}
    for row in candidate_audit:
        reason = str(row.get("reject_reason", "unknown"))
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    ordered_pairs_total = len(valid_keys) * max(len(valid_keys) - 1, 0)
    time_index_excluded = max(ordered_pairs_total - len(candidate_audit), 0)
    if time_index_excluded:
        reason_counts["time_index_excluded"] = time_index_excluded
    edge_reason_counts: dict[str, int] = {}
    for row in scored_edges:
        reason = str(row.get("reject_reason", "unknown"))
        edge_reason_counts[reason] = edge_reason_counts.get(reason, 0) + 1
    return paths, {
        "candidate_rows": candidate_audit,
        "edge_rows": scored_edges,
        "candidate_reason_counts": reason_counts,
        "edge_reason_counts": edge_reason_counts,
        "summary": {
            "valid_trajectories": len(valid_keys),
            "ordered_pairs_total": ordered_pairs_total,
            "time_index_excluded": time_index_excluded,
            "spatiotemporal_examined": len(candidate_audit),
            "physical_candidates": sum(bool(row.get("accepted")) for row in candidate_audit),
            "similarity_scored": len(scored_edges),
            "graph_edges": graph.number_of_edges(),
        },
    }
