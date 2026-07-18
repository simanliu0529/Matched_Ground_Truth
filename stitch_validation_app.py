"""Streamlit：真实长轨迹切割后的全局拼接可视化验证。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from auto_tune_threshold import auto_tune_similarity_threshold
from src.edge_scorer import (
    fit_edge_probability_scorer, make_edge_features, make_edge_similarity_details,
)
from src.shared_calibration import run_shared_calibration
from stitch_db_app import CHECKPOINT_MAP, checkpoint_points, load_checkpoints
from src.stitch_validation import build_cut_validation_set, evaluate_stitch_paths
from src.trajectory_stitching import (
    Candidate, StitchingConfig, compute_behavior_similarity,
    compute_breakpoint_continuity, compute_lane_consistency, compute_style_similarity,
    extract_fragment_profile, extract_kinematic_features, find_global_stitch_paths,
)

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "artifacts" / "fragments_slice.pkl"
RADAR_FEATURE_NAMES = [
    "均速", "速度标准差", "速度P10", "速度P50", "速度P90", "加速度标准差",
    "加速度变化率标准差", "主车道占比", "车道熵", "起始端速度", "末端速度",
    "起始端加速度", "末端加速度", "起始速度趋势", "末端速度趋势",
]


@st.cache_resource(show_spinner="正在加载两个前端共用的验证模型与阈值……")
def shared_calibration():
    return run_shared_calibration(SOURCE)


def chart(figure: go.Figure, *, key: str) -> None:
    try:
        st.plotly_chart(figure, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(figure, use_container_width=True, key=key)


def radar_features(trajectory: pd.DataFrame) -> list[float]:
    feature = extract_kinematic_features(trajectory)
    return [
        feature.mean_speed_kmh, feature.speed_std_kmh, feature.speed_p10_kmh,
        feature.speed_p50_kmh, feature.speed_p90_kmh, feature.acceleration_std_mps2,
        feature.jerk_std_mps3, feature.dominant_lane_ratio, feature.lane_entropy,
        feature.start_speed_kmh, feature.end_speed_kmh, feature.start_acceleration_mps2,
        feature.end_acceleration_mps2, feature.start_speed_trend_kmhps, feature.end_speed_trend_kmhps,
    ]


def main() -> None:
    st.set_page_config(page_title="轨迹拼接真值验证", layout="wide")
    st.title("真实长轨迹切割：全局拼接验证")
    st.caption("数据库拼接前端：http://localhost:8501（使用 launch_apps.py 可同时启动）")
    st.caption("每条真值连续轨迹被人为挖去 5–15 秒盲区；颜色表示原始真值 ID。")
    if not SOURCE.exists():
        st.error(f"未找到真实轨迹缓存：{SOURCE}")
        st.stop()
    with st.sidebar:
        checkpoints = load_checkpoints(CHECKPOINT_MAP)
        st.caption(f"自动读取卡口：{len(checkpoints)} 个（{CHECKPOINT_MAP.name}）")
        st.info("共享参数：20 条真值轨迹、随机种子 42、盲区 5–15s、最大拼接间隔 30s。")
        if st.button("清除缓存并重新校准", type="primary"):
            shared_calibration.clear()
            st.rerun()
    calibration = shared_calibration()
    dataset = calibration["dataset"]
    config = calibration["config"]
    scorer = calibration["scorer"]
    threshold = calibration["threshold"]
    score_report = calibration["report"]
    paths = calibration["paths"]
    threshold_label = "共享候选边接受阈值"
    owner = dataset["owner_by_fragment"]
    path_rows = []
    for path_index, path in enumerate(paths, start=1):
        path_owners = {owner[item] for item in path}
        path_rows.append({"path": path_index, "fragment_count": len(path), "truth_id": ", ".join(sorted(path_owners)), "is_pure": len(path_owners) == 1, "fragments": " → ".join(path)})
    table = pd.DataFrame(path_rows)
    metrics = calibration["metrics"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(threshold_label, f"{threshold:.3f}")
    col2.metric("边准确率", f"{metrics['precision']:.1%}")
    col3.metric("边召回率", f"{metrics['recall']:.1%}")
    col4.metric("边 F1", f"{metrics['f1']:.1%}")
    train_owner_count = score_report.attrs.get("training_owner_count", 0)
    validation_owner_count = score_report.attrs.get("validation_owner_count", 0)
    if train_owner_count or validation_owner_count:
        st.caption(
            f"分组训练：训练原始轨迹 {train_owner_count} 条；"
            f"独立验证原始轨迹 {validation_owner_count} 条。当前阈值只由验证组确定。"
        )
    else:
        st.warning("独立验证组未同时形成正、负候选边，本次已退回规则评分。")
    st.subheader("全局最优链与真值一致性")
    st.dataframe(table if not table.empty else pd.DataFrame({"提示": ["没有满足全部漏斗约束的拼接链"]}), width="stretch", hide_index=True)
    options = list(dataset["truth"])
    if not options:
        st.warning("没有真值轨迹可供展示")
        return
    truth_id = st.selectbox("选择一条原始真值轨迹", options)
    checkpoint_mileages = checkpoints
    piece_ids = [piece_id for piece_id, source_id in owner.items() if source_id == truth_id]
    truth = dataset["truth"][truth_id]
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=truth["TIME"] / 1000, y=truth["Tpointno"], name="真值连续轨迹", mode="lines", line=dict(color="#9aa0a6", dash="dot", width=3)))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for index, piece_id in enumerate(piece_ids):
        piece = dataset["fragments"][piece_id]
        figure.add_trace(go.Scatter(x=piece["TIME"] / 1000, y=piece["Tpointno"], name=piece_id.rsplit("__", 1)[-1], mode="lines+markers", line=dict(color=palette[index % len(palette)], width=4)))
        gates = checkpoint_points(piece, checkpoint_mileages)
        if not gates.empty:
            figure.add_trace(go.Scatter(
                x=gates["TIME"] / 1000, y=gates["Tpointno"], mode="markers",
                marker=dict(symbol="square", size=12, color=palette[index % len(palette)],
                            line=dict(color="white", width=1)),
                name=f"{piece_id.rsplit('__', 1)[-1]} 卡口", showlegend=False,
                hovertemplate="时间=%{x:.3f}s<br>卡口里程=%{y:.1f}m<extra></extra>",
            ))
    figure.update_layout(height=500, xaxis_title="绝对时间 (s)", yaxis_title="Tpointno / 位置 (m)")
    chart(figure, key=f"validation_timeline_{truth_id}")
    st.subheader("断点拼接质量雷达图")
    quality = []
    for left_id, right_id in zip(piece_ids, piece_ids[1:]):
        left = extract_fragment_profile(dataset["fragments"][left_id], config)
        right = extract_fragment_profile(dataset["fragments"][right_id], config)
        gap_s = (right.head.start_time_ms - left.tail.end_time_ms) / 1000.0
        gap_m = abs(right.head.start_position_m - left.tail.end_position_m)
        candidate = Candidate(right_id, gap_s, gap_m, gap_m / max(gap_s, 0.05) * 3.6)
        quality.append({
            "断点": f"part_{len(quality)+1}→part_{len(quality)+2}",
            "运动学连续性": compute_breakpoint_continuity(left.tail, right.head, candidate),
            "局部行为形态": compute_behavior_similarity(left.style, right.style),
            "全段风格": compute_style_similarity(left.style, right.style),
            "车道/方向": compute_lane_consistency(left.tail, right.head),
            "细项": make_edge_similarity_details(make_edge_features(left, right, candidate)),
        })
    quality_radar = go.Figure()
    for row in quality:
        quality_dims = list(row["细项"])
        values = [row["细项"][name] for name in quality_dims]
        quality_radar.add_trace(go.Scatterpolar(
            r=values + [values[0]], theta=quality_dims + [quality_dims[0]],
            fill="toself", name=row["断点"],
        ))
    quality_radar.update_layout(height=430, polar=dict(radialaxis=dict(range=[0, 1], visible=True)))
    chart(quality_radar, key=f"validation_quality_radar_{truth_id}")
    st.subheader("驾驶运动统计特征雷达图")
    comparison_names = ["真值连续轨迹"] + [piece_id.rsplit("__", 1)[-1] for piece_id in piece_ids]
    comparison_vectors = [radar_features(truth)] + [radar_features(dataset["fragments"][piece_id]) for piece_id in piece_ids]
    feature_matrix = pd.DataFrame(comparison_vectors, index=comparison_names, columns=RADAR_FEATURE_NAMES)
    minimum = feature_matrix.min(axis=0)
    span = (feature_matrix.max(axis=0) - minimum).replace(0, 1.0)
    normalized = (feature_matrix - minimum) / span
    radar = go.Figure()
    theta = RADAR_FEATURE_NAMES + [RADAR_FEATURE_NAMES[0]]
    for name, values in normalized.iterrows():
        radar.add_trace(go.Scatterpolar(r=values.tolist() + [float(values.iloc[0])], theta=theta, fill="toself", name=name))
    radar.update_layout(height=560, polar=dict(radialaxis=dict(visible=True, range=[0, 1])))
    chart(radar, key=f"validation_feature_radar_{truth_id}")
    with st.expander("雷达图原始特征值"):
        st.dataframe(feature_matrix.round(3), width="stretch")
    with st.expander("候选边评分分布"):
        if "split" in score_report.columns and (score_report["split"] == "validation").any():
            st.caption("以下仅展示独立验证集概率；训练集概率不参与阈值选择。")
            st.bar_chart(score_report.loc[score_report["split"] == "validation", "probability"])
        else:
            st.bar_chart(score_report["probability"])


if __name__ == "__main__":
    main()
