"""Streamlit：DB 原始轨迹多约束拼接及质量可视化。"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stitch_db_pipeline import load_trajectories_from_db, run_stitching
from src.shared_calibration import run_shared_calibration
from src.trajectory_stitching import StitchingConfig

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = r"I:\匹配真值0711\20260710_125600_540s-北京向\20260710_125600_540s-北京向.db"
CHECKPOINT_MAP = ROOT / "试验段卡口IP映射.json"
CALIBRATION_SOURCE = ROOT / "artifacts" / "fragments_slice.pkl"


@st.cache_resource(show_spinner="正在加载两个前端共用的验证模型与阈值……")
def shared_calibration():
    return run_shared_calibration(CALIBRATION_SOURCE)


def chart(figure, *, key: str):
    try:
        st.plotly_chart(figure, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(figure, use_container_width=True, key=key)


def parse_checkpoint_mileages(raw: str) -> list[float]:
    """解析逗号/中文逗号分隔的卡口里程。"""
    values = []
    for item in raw.replace("，", ",").split(","):
        item = item.strip()
        if item:
            values.append(float(item))
    return sorted(set(values))


def load_checkpoints(path: Path, direction: int | None = None) -> list[dict]:
    """读取卡口映射并按卡口编号去重；K1109+443 转换为 1109443 米。"""
    if not path.exists():
        return []
    direction_name = {1: "港澳向", 2: "北京向"}.get(direction)
    records = json.loads(path.read_text(encoding="utf-8"))
    checkpoints: dict[str, dict] = {}
    for row in records:
        if direction_name and row.get("方向") != direction_name:
            continue
        match = re.fullmatch(r"K(\d+)\+(\d+)", str(row.get("里程桩号", "")).strip(), re.I)
        if not match:
            continue
        label = str(row.get("卡口编号") or row.get("ip") or row["里程桩号"])
        checkpoints[label] = {
            "label": label, "mileage": float(match.group(1)) * 1000 + float(match.group(2)),
            "milepost": row["里程桩号"], "direction": row.get("方向", ""),
        }
    return sorted(checkpoints.values(), key=lambda item: item["mileage"])


def checkpoint_points(df: pd.DataFrame, checkpoints: list) -> pd.DataFrame:
    """优先使用 label_gui 确认的抓拍；否则推断轨迹穿越卡口的时刻。"""
    confirmed = df.attrs.get("checkpoint_events", [])
    if confirmed:
        rows = []
        for event in confirmed:
            rows.append({
                "TIME": event["time_ms"], "Tpointno": event["mileage"],
                "_checkpoint_label": event["label"],
                "_checkpoint_milepost": str(event["mileage"]),
                "_checkpoint_source": "真实抓拍/已确认标注",
                "_checkpoint_plate": event.get("plate", ""),
            })
        return pd.DataFrame(rows)
    for column in ("is_checkpoint", "checkpoint", "IsCheckpoint"):
        if column in df.columns:
            return df[pd.to_numeric(df[column], errors="coerce").fillna(0).astype(bool)]
    rows = []
    positions = pd.to_numeric(df["Tpointno"], errors="coerce")
    if positions.empty or positions.isna().all():
        return df.iloc[0:0]
    lower, upper = positions.min(), positions.max()
    for checkpoint in checkpoints:
        mileage = float(checkpoint["mileage"] if isinstance(checkpoint, dict) else checkpoint)
        if lower <= mileage <= upper:
            row = df.loc[(positions - mileage).abs().idxmin()].copy()
            row["_checkpoint_label"] = checkpoint.get("label", str(mileage)) if isinstance(checkpoint, dict) else str(mileage)
            row["_checkpoint_milepost"] = checkpoint.get("milepost", str(mileage)) if isinstance(checkpoint, dict) else str(mileage)
            row["_checkpoint_source"] = "轨迹穿越里程推断"
            row["_checkpoint_plate"] = ""
            rows.append(row)
    return pd.DataFrame(rows).drop_duplicates(subset=["TIME", "_checkpoint_label"]) if rows else df.iloc[0:0]


def checkpoint_labels_for_track(df: pd.DataFrame, checkpoints: list[dict]) -> set[str]:
    """统计轨迹覆盖的唯一卡口；确认抓拍与里程穿越取并集。"""
    labels = {str(event["label"]) for event in df.attrs.get("checkpoint_events", [])}
    positions = pd.to_numeric(df["Tpointno"], errors="coerce")
    if positions.empty or positions.isna().all():
        return labels
    lower, upper = float(positions.min()), float(positions.max())
    labels.update(
        checkpoint["label"] for checkpoint in checkpoints
        if lower <= float(checkpoint["mileage"]) <= upper
    )
    return labels


def build_checkpoint_statistics(trajectories, chains, checkpoints):
    """生成拼接前/后卡口覆盖分布和链长度分布。"""
    by_track = {
        tid: checkpoint_labels_for_track(frame, checkpoints)
        for tid, frame in trajectories.items()
    }
    before_counts = [len(labels) for labels in by_track.values()]
    after_counts = [len(set().union(*(by_track.get(tid, set()) for tid in chain))) for chain in chains]
    max_count = max(before_counts + after_counts + [0])
    distribution = []
    for count in range(max_count + 1):
        before_n = before_counts.count(count)
        after_n = after_counts.count(count)
        distribution.append({
            "经过卡口数": count,
            "拼接前车辆数": before_n,
            "拼接前占比": before_n / len(before_counts) if before_counts else 0.0,
            "拼接后链数": after_n,
            "拼接后占比": after_n / len(after_counts) if after_counts else 0.0,
        })
    chain_lengths = pd.Series([len(chain) for chain in chains], dtype=int).value_counts().sort_index()
    chain_distribution = pd.DataFrame({
        "链包含原始轨迹数": chain_lengths.index,
        "链数量": chain_lengths.values,
        "占全部链比例": chain_lengths.values / max(len(chains), 1),
    })
    return pd.DataFrame(distribution), chain_distribution


def rebuild_chains(mapping):
    max_ci = max(mapping.values()) if mapping else 0
    chains = [[] for _ in range(max_ci + 1)]
    for tid, ci in mapping.items():
        if ci >= 0:
            chains[ci].append(tid)
    return [c for c in chains if c]


def radar_plot(metrics: list[dict], label: str):
    """细粒度断点质量雷达图，每条 trace 表示一对相邻轨迹。"""
    fig = go.Figure()
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
              "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
    for i, pair in enumerate(metrics):
        c = colors[i % len(colors)]
        details = pair.get("details", {})
        if details:
            labels = list(details)
            values = [details[name] for name in labels]
        else:
            labels = ["运动学连续性", "行为相似度", "风格相似度", "车道一致性"]
            values = [pair[d] for d in ("kinematics", "behavior", "style", "lane")]
        r = values + [values[0]]
        theta = labels + [labels[0]]
        fig.add_trace(go.Scatterpolar(
            r=r, theta=theta,
            name=f"{pair['from'][:12]}→{pair['to'][:12]}",
            line=dict(color=c, width=2),
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(range=[0, 1], tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1])),
        height=380, title=label,
    )
    return fig


def continuity_table(metrics: list[dict]):
    """逐对连续性指标表格。"""
    rows = []
    for pair in metrics:
        rows.append({
            "A→B": f"{pair['from'][:14]}→{pair['to'][:14]}",
            "Δt(s)": pair["time_gap_s"],
            "Δm(m)": pair["mileage_gap_m"],
            "估算速度(km/h)": pair["implied_speed_kmh"],
            "运动学": pair["kinematics"],
            "行为": pair["behavior"],
            "风格": pair["style"],
            "车道": pair["lane"],
        })
    return pd.DataFrame(rows)


def timeline_plot_chain(trajectories, chain_track_ids, label, checkpoint_mileages=None):
    """绘制一条链中所有原始轨迹（里程-时间），不同颜色标不同 track_id。"""
    fig = go.Figure()
    n = len(chain_track_ids)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
              "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
    show_gaps = n <= 10
    checkpoint_mileages = checkpoint_mileages or []
    for i, tid in enumerate(chain_track_ids):
        df = trajectories.get(tid)
        if df is None or df.empty:
            continue
        c = colors[i % len(colors)]
        label_t = f"{tid[:12]}..." if len(tid) > 14 else tid
        fig.add_trace(go.Scatter(
            x=df["TIME"] / 1000, y=df["Tpointno"],
            name=label_t, mode="lines+markers",
            line=dict(color=c, width=3), marker=dict(size=4),
        ))
        gates = checkpoint_points(df, checkpoint_mileages)
        if not gates.empty:
            fig.add_trace(go.Scatter(
                x=gates["TIME"] / 1000, y=gates["Tpointno"],
                name=f"{label_t} 卡口", mode="markers",
                marker=dict(symbol="square", size=11, color=c,
                            line=dict(color="white", width=1)),
                hovertemplate="卡口=%{customdata[0]}<br>轨迹=%{customdata[1]}<br>来源=%{customdata[2]}<br>车牌=%{customdata[3]}<br>时间=%{x:.3f}s<br>里程=%{y:.1f}m<extra></extra>",
                customdata=list(zip(
                    gates["_checkpoint_label"], [tid] * len(gates),
                    gates["_checkpoint_source"], gates["_checkpoint_plate"],
                )), showlegend=False,
            ))
        if show_gaps and i > 0:
            prev_df = trajectories.get(chain_track_ids[i - 1])
            if prev_df is not None and not prev_df.empty:
                gap = df["TIME"].iloc[0] - prev_df["TIME"].iloc[-1]
                fig.add_annotation(
                    x=prev_df["TIME"].iloc[-1] / 1000 + gap / 2000,
                    y=(prev_df["Tpointno"].iloc[-1] + df["Tpointno"].iloc[0]) / 2,
                    text=f"{gap:.0f}ms" if abs(gap) < 1000 else f"{gap/1000:.0f}s",
                    showarrow=False, font=dict(size=9, color="gray"))
    fig.update_layout(height=400, title=f"{label} ({n} 条轨迹)",
                      xaxis_title="时间 (s)", yaxis_title="里程 (m)")
    return fig


def main():
    st.set_page_config(page_title="DB光栅轨迹拼接", layout="wide")
    st.title("光纤光栅轨迹拼接 — 原始轨迹链")
    st.caption("验证前端：http://localhost:8502（使用 launch_apps.py 可同时启动）")
    st.caption("真实轨迹切割仅用于训练评分器；推理直接拼接数据库中的原始 track_id。"
               "单条链表示轨迹没有断裂或没有可靠后继，多条链表示跨轨迹连续衔接。")

    state = st.session_state

    with st.sidebar:
        st.header("数据源")
        db_path = st.text_input("数据库路径", value=str(DEFAULT_DB))
        direction = st.selectbox("行驶方向", [2, 1],
                                 format_func=lambda x: {1: "港澳向", 2: "北京向"}[x])
        load_all = st.checkbox("加载全部轨迹", value=True)
        if not load_all:
            max_tracks = st.slider("最大轨迹数", 10, 500, 100)

        st.divider()
        st.header("参数")
        n_train = st.slider("训练用轨迹数", 50, 500, 200)
        n_pieces = st.slider("每段切分数", 2, 5, 3)
        gap_s = st.slider("段间间隙 (s)", 5, 60, 10)
        max_gap = st.slider("拼接最大间隔 (s)", 0, 300, 30)
        checkpoints = load_checkpoints(CHECKPOINT_MAP, direction)
        st.caption(f"自动读取卡口：{len(checkpoints)} 个（{CHECKPOINT_MAP.name}）")
        min_pts = st.slider("最少点数", 10, 100, 20)
        run_btn = st.button("加载并拼接", type="primary")

    if run_btn or ("result" not in state and Path(db_path).exists()):
        db = Path(db_path)
        if not db.exists():
            st.error(f"数据库不存在: {db}")
            st.stop()

        status = st.status("加载中...", expanded=True)

        def cb(msg):
            status.write(msg)

        status.write("读取轨迹...")
        trajectories = load_trajectories_from_db(
            db, direction=direction, min_points=min_pts,
            max_tracks=None if load_all else max_tracks,
            progress_callback=cb,
        )
        if not trajectories:
            st.error("未读取到有效轨迹")
            st.stop()

        config = StitchingConfig(max_gap_seconds=float(max_gap),
                                 max_gap_distance_m=5000.0, allowed_lane_delta=2)
        status.write("训练并拼接...")
        calibration = shared_calibration()
        result = run_stitching(
            trajectories, config=config,
            n_train_tracks=n_train, n_pieces=n_pieces, gap_s=float(gap_s),
            progress_callback=cb,
            calibration=calibration,
        )
        if result.get("error"):
            st.error(result["error"])
            st.stop()

        state["result"] = result
        state["trajectories"] = trajectories

        # 初始化映射：每条原始轨迹为一个独立链
        mapping = {}
        all_tids = list(trajectories.keys())
        chains = result.get("chains", [])
        chained_tids = {tid for c in chains for tid in c}
        for ci, chain in enumerate(chains):
            for tid in chain:
                mapping[tid] = ci
        next_ci = len(chains)
        for tid in all_tids:
            if tid not in mapping:
                mapping[tid] = next_ci
                next_ci += 1
        state["mapping"] = mapping
        state["unsaved"] = False

        status.write("完成")
        status.update(state="complete")
        st.rerun()

    if "result" not in state:
        st.info("请在侧边栏配置后点击「加载并拼接」")
        st.stop()

    result = state["result"]
    trajectories = state["trajectories"]
    mapping = state["mapping"]
    chains = rebuild_chains(mapping)
    stitched_chains = result.get("stitched_chains", [c for c in result.get("chains", []) if len(c) > 1])
    scorer = result["scorer"]
    threshold = result["threshold"]
    checkpoint_mileages = checkpoints

    # 统计
    all_tids = set(trajectories.keys())
    stitched_tids = {tid for c in stitched_chains for tid in c}

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("总链数", len(chains))
    col2.metric("多轨迹链", len(stitched_chains))
    col3.metric("已拼接轨迹", f"{len(stitched_tids)}/{len(all_tids)}")
    if scorer:
        col4.metric("模型置信度", f"{scorer.confidence:.3f}" if scorer.confidence else "规则")
        col5.metric("ML权重", f"{scorer.blend_weight:.3f}" if scorer.blend_weight else "规则")
    col6.metric("边概率阈值", f"{threshold:.3f}")
    calibration_metrics = result.get("calibration_metrics") or {}
    if calibration_metrics:
        st.caption(
            "共享验证结果："
            f"准确率 {calibration_metrics['precision']:.1%} · "
            f"召回率 {calibration_metrics['recall']:.1%} · "
            f"F1 {calibration_metrics['f1']:.1%}。"
            "该模型、阈值和验证划分与 8502 验证页面完全相同。"
        )

    tab_viz, tab_stats, tab_edit, tab_all, tab_save = st.tabs(
        ["拼接结果", "卡口与链统计", "链编辑", "全部轨迹", "保存/加载"])

    # === Tab 1: 结果总览 ===
    with tab_viz:
        st.subheader("拼接结果")
        st.caption("单条轨迹会完整保留；多轨迹链按时间顺序展示每个真实拼接断点。")
        with st.expander("雷达图与拼接判断依据"):
            st.markdown("""
雷达图的每条线代表一条相邻边 `A→B`，数值越接近 1 表示越连续。图中展示端点速度、加速度、jerk、速度/加速度趋势、位置外推残差、盲区平均速度、方向、车道、局部行为和速度—加速度—jerk 状态指纹。

实际拼接先经过时间正序、最大时间间隔、最大空间距离、盲区速度和车道差等硬约束；然后使用 34 个边特征计算概率。模型特征包含 9 个断点运动学特征、20 个局部行为特征、4 个全段风格特征和 1 个车道特征。雷达图是这些特征的可解释视图，不是另一个独立评分器。
            """)
        if not chains:
            st.warning("暂无链")
        else:
            display_chains = sorted(chains, key=len, reverse=True)
            chain_opts = [f"链 {i+1} ({len(c)} 条轨迹)"
                          for i, c in enumerate(display_chains)]
            sel_idx = st.selectbox("选择链", range(len(display_chains)),
                                   format_func=lambda i: chain_opts[i])
            sel_chain = display_chains[sel_idx]

            col_left, col_right = st.columns([3, 2])
            with col_left:
                fig = timeline_plot_chain(trajectories, sel_chain, f"链 {sel_idx+1}", checkpoint_mileages)
                chart(fig, key=f"result_timeline_{sel_idx}")
                info = []
                for tid in sel_chain:
                    df = trajectories[tid]
                    info.append({"轨迹ID": tid[:20], "点数": len(df),
                                 "时长(s)": f"{(df['TIME'].iloc[-1]-df['TIME'].iloc[0])/1000:.0f}",
                                 "里程": f"{df['Tpointno'].iloc[0]:.0f}–{df['Tpointno'].iloc[-1]:.0f}"})
                st.dataframe(pd.DataFrame(info), width="stretch", hide_index=True)

            with col_right:
                # 获取该链的逐对指标
                all_metrics = result.get("chain_metrics", [])
                cm = all_metrics[sel_idx] if sel_idx < len(all_metrics) else []
                if cm:
                    chart(radar_plot(cm, f"链{sel_idx+1} 拼接质量"), key=f"result_radar_{sel_idx}")
                    with st.expander("逐对连续性指标"):
                        st.dataframe(continuity_table(cm), width="stretch", hide_index=True)

        with st.expander("全部链叠加图（前15链）"):
            overview = go.Figure()
            colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                      "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
            for ci, chain in enumerate(sorted(chains, key=len, reverse=True)[:15]):
                c = colors[ci % len(colors)]
                for fid in chain:
                    df = trajectories.get(fid)
                    if df is None:
                        continue
                    overview.add_trace(go.Scatter(
                        x=df["TIME"] / 1000, y=df["Tpointno"],
                        name=f"链{ci+1}" if fid == chain[0] else None,
                        mode="lines", line=dict(color=c, width=1),
                        showlegend=fid == chain[0],
                    ))
                    gates = checkpoint_points(df, checkpoint_mileages)
                    if not gates.empty:
                        overview.add_trace(go.Scatter(
                            x=gates["TIME"] / 1000, y=gates["Tpointno"],
                            mode="markers", marker=dict(symbol="square", size=8, color=c),
                            showlegend=False, name=f"链{ci+1}卡口",
                        ))
            overview.update_layout(height=600, xaxis_title="时间 (s)", yaxis_title="里程 (m)")
            chart(overview, key="all_chains_overview")

    # === Tab 2: 卡口覆盖及拼接变化 ===
    with tab_stats:
        st.subheader("拼接前后卡口覆盖变化")
        checkpoint_stats, chain_stats = build_checkpoint_statistics(
            trajectories, chains, checkpoint_mileages,
        )
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("拼接前轨迹数", len(trajectories))
        s2.metric("拼接后链数", len(chains), delta=len(chains) - len(trajectories))
        s3.metric("减少的独立轨迹单元", len(trajectories) - len(chains))
        s4.metric("最长链", max((len(chain) for chain in chains), default=0))

        plot_frame = checkpoint_stats.melt(
            id_vars="经过卡口数",
            value_vars=["拼接前占比", "拼接后占比"],
            var_name="阶段", value_name="车辆/链占比",
        )
        coverage_fig = go.Figure()
        for stage, color in (("拼接前占比", "#1f77b4"), ("拼接后占比", "#ff7f0e")):
            stage_rows = plot_frame[plot_frame["阶段"] == stage]
            coverage_fig.add_trace(go.Bar(
                x=stage_rows["经过卡口数"], y=stage_rows["车辆/链占比"],
                name=stage.replace("占比", ""), marker_color=color,
                text=[f"{value:.1%}" for value in stage_rows["车辆/链占比"]],
                textposition="outside",
            ))
        coverage_fig.update_layout(
            barmode="group", height=430, xaxis_title="经过的唯一卡口数量",
            yaxis_title="占比", yaxis_tickformat=".0%",
        )
        chart(coverage_fig, key="checkpoint_coverage_distribution")
        st.dataframe(
            checkpoint_stats.style.format({"拼接前占比": "{:.2%}", "拼接后占比": "{:.2%}"}),
            width="stretch", hide_index=True,
        )

        st.subheader("拼接得到的链长度变化")
        st.dataframe(
            chain_stats.style.format({"占全部链比例": "{:.2%}"}),
            width="stretch", hide_index=True,
        )

    # === Tab 2: 链编辑 ===
    with tab_edit:
        st.subheader("链编辑")
        st.caption("选中轨迹 → 移出/拆分/合并到其他链")
        if not chains:
            st.warning("暂无链")
        else:
            chain_opts = [f"链 {i+1} ({len(c)} 条)" for i, c in enumerate(chains)]
            sel_idx = st.selectbox("选择链", range(len(chains)),
                                   format_func=lambda i: chain_opts[i], key="edit_sel")
            sel_chain = chains[sel_idx]

            col_a, col_b = st.columns([2, 1])
            with col_a:
                selected = st.multiselect("选择轨迹", options=sel_chain, default=[],
                                          format_func=lambda x: f"{x[:20]} ({len(trajectories[x])}pts)")
                info = [{"轨迹ID": t[:20], "点数": len(trajectories[t]),
                         "时长(s)": f"{(trajectories[t]['TIME'].iloc[-1]-trajectories[t]['TIME'].iloc[0])/1000:.0f}"}
                        for t in sel_chain]
                st.dataframe(pd.DataFrame(info), width="stretch", hide_index=True)

            with col_b:
                st.markdown("**操作**")
                if st.button("→ 独立成链") and selected:
                    for t in selected:
                        mapping[t] = len(chains)
                        chains.append([t])
                    state["unsaved"] = True
                    st.rerun()
                if st.button("移除（悬空）") and selected:
                    for t in selected:
                        mapping[t] = -1
                    state["unsaved"] = True
                    st.rerun()
                if st.button("清空此链") and sel_chain:
                    for t in sel_chain:
                        mapping[t] = -1
                    state["unsaved"] = True
                    st.rerun()
                tgt = st.number_input("合并到链#", 1, len(chains), sel_idx + 1, step=1)
                if st.button("合并") and tgt != sel_idx + 1:
                    for t in sel_chain:
                        mapping[t] = tgt - 1
                    state["unsaved"] = True
                    st.rerun()

            if sel_chain:
                fig = timeline_plot_chain(trajectories, sel_chain, f"链 {sel_idx+1}", checkpoint_mileages)
                col_c, col_m = st.columns([3, 2])
                with col_c:
                    chart(fig, key=f"edit_timeline_{sel_idx}")
                with col_m:
                    all_metrics = result.get("chain_metrics", [])
                    cm = all_metrics[sel_idx] if sel_idx < len(all_metrics) else []
                    if cm:
                        chart(radar_plot(cm, f"链{sel_idx+1} 拼接质量"), key=f"edit_radar_{sel_idx}")
                        with st.expander("逐对连续性指标"):
                            st.dataframe(continuity_table(cm), width="stretch", hide_index=True)

    # === Tab 3: 全部轨迹 ===
    with tab_all:
        st.subheader(f"全部轨迹 ({len(trajectories)})")
        rows = []
        for tid in sorted(trajectories, key=lambda k: trajectories[k]["TIME"].iloc[0]):
            df = trajectories[tid]
            ci = mapping.get(tid, -1)
            rows.append({"轨迹ID": tid[:20], "点数": len(df),
                         "时长(s)": f"{(df['TIME'].iloc[-1]-df['TIME'].iloc[0])/1000:.0f}",
                         "里程": f"{df['Tpointno'].iloc[0]:.0f}–{df['Tpointno'].iloc[-1]:.0f}",
                         "所属链": f"链 {ci+1}" if ci >= 0 else "未分配"})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=600)
        if st.button("清理空链"):
            state["mapping"] = {t: c for t, c in mapping.items() if c >= 0}
            state["unsaved"] = True
            st.rerun()

    # === Tab 4: 保存/加载 ===
    with tab_save:
        st.subheader("保存/加载编辑状态")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("保存"):
                (ROOT / "stitch_saves").mkdir(exist_ok=True)
                fname = f"stitch_state_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                path = ROOT / "stitch_saves" / fname
                path.write_text(json.dumps({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "db_path": db_path, "direction": direction,
                    "chains": rebuild_chains(mapping),
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                state["unsaved"] = False
                st.success(f"已保存: {path}")
        with c2:
            save_dir = ROOT / "stitch_saves"
            save_dir.mkdir(exist_ok=True)
            files = sorted(save_dir.glob("*.json"))
            if files:
                sel = st.selectbox("加载存档", files, format_func=lambda p: p.name)
                if st.button("加载"):
                    data = json.loads(sel.read_text(encoding="utf-8"))
                    loaded = {}
                    for ci, chain in enumerate(data.get("chains", [])):
                        for t in chain:
                            loaded[t] = ci
                    for t in trajectories:
                        if t not in loaded:
                            loaded[t] = -1
                    state["mapping"] = loaded
                    state["unsaved"] = True
                    st.rerun()
            else:
                st.info("暂无存档")

        if state.get("unsaved"):
            st.warning("有未保存的修改", icon="⚠")


if __name__ == "__main__":
    main()
