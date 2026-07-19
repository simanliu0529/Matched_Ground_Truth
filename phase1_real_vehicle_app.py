"""独立 Streamlit 页面：0711 人工真值车第一阶段时空核验。"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from phase1_complete_chain import run_complete_chain
from phase1_real_vehicle_audit import run_audit
from phase2_random_forest import load_phase2_artifacts, run_phase2_random_forest


st.set_page_config(page_title="真实车第一阶段核验", layout="wide")
st.title("鄂AFQ6518：第一阶段人工真值轨迹核验")
st.caption("GPS仅作为辅助目视图层，不参与轨迹ID判定、评分或验收。")


@st.cache_resource(show_spinner="正在只读加载数据库并生成第一阶段图表……")
def load_bundle():
    audit = run_audit(write_outputs=True)
    complete_chain = run_complete_chain(audit, write_outputs=True)
    return audit, complete_chain


@st.cache_resource(show_spinner="正在加载第二阶段随机森林与敏感性分析结果……")
def load_phase2_bundle():
    try:
        return load_phase2_artifacts()
    except (FileNotFoundError, OSError, ValueError):
        return run_phase2_random_forest(write_outputs=True)


try:
    bundle, complete_chain = load_bundle()
except Exception as exc:  # pragma: no cover - Streamlit 展示层
    st.exception(exc)
    st.stop()

try:
    phase2 = load_phase2_bundle()
except Exception as exc:  # pragma: no cover - 保留第一阶段页面可用
    phase2 = None
    phase2_error = exc

checkpoints = bundle.checkpoint_rows
overlaps = bundle.overlap_rows
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("人工真值ID", len(bundle.truth["ordered_track_ids"]))
m2.metric("人工真值边", len(bundle.truth["ordered_track_ids"]) - 1)
m3.metric("卡口记录", len(checkpoints))
m4.metric("最大光栅时间差", f"{checkpoints['track_time_error_s'].abs().max():.3f}s")
m5.metric(
    "最大光栅-GPS时间差",
    f"{checkpoints['raster_gps_time_difference_s'].abs().max():.3f}s",
    help="光栅到达抓拍位置的时刻减去GPS到达同一位置的时刻",
)

st.plotly_chart(bundle.figure, use_container_width=True, key="phase1_0711_real_vehicle")
st.caption(
    "灰色区域表示相邻真值ID同时存在的时间段；红色菱形为卡口抓拍时刻和前22m抓拍位置，"
    "红色空心圆为目视真值光栅ID到达该位置的时刻，黑色叉号为GPS辅助到达时刻。"
)

display = checkpoints.copy()
display["光栅预测过卡时间"] = pd.to_datetime(
    display["track_predicted_crossing_time_ms"], unit="ms", utc=True
).dt.tz_convert("Asia/Shanghai").dt.strftime("%H:%M:%S.%f").str[:-3]
display["GPS辅助过卡时间"] = pd.to_datetime(
    display["gps_predicted_crossing_time_ms"], unit="ms", utc=True
).dt.tz_convert("Asia/Shanghai").dt.strftime("%H:%M:%S.%f").str[:-3]
display = display.rename(
    columns={
        "gantry_key": "卡口",
        "capture_time": "抓拍时间",
        "matched_track_id": "目视真值ID",
        "truth_lane": "抓拍车道",
        "track_lane_at_capture": "光栅车道",
        "capture_mileage": "前22m抓拍位置(m)",
        "track_time_error_s": "光栅时间差(s)",
        "track_mileage_error_at_capture_m": "抓拍时刻光栅里程差(m)",
        "gps_time_error_s": "GPS辅助时间差(s)",
        "raster_gps_time_difference_s": "光栅-GPS时间差(s)",
        "gps_mileage_error_at_capture_m": "抓拍时刻GPS里程差(m)",
    }
)[
    [
        "卡口",
        "抓拍时间",
        "抓拍车道",
        "目视真值ID",
        "前22m抓拍位置(m)",
        "光栅预测过卡时间",
        "光栅时间差(s)",
        "抓拍时刻光栅里程差(m)",
        "光栅车道",
        "GPS辅助过卡时间",
        "GPS辅助时间差(s)",
        "光栅-GPS时间差(s)",
        "抓拍时刻GPS里程差(m)",
    ]
]
st.subheader("卡口时空对应明细")
st.dataframe(
    display.style.format(
        {
            "前22m抓拍位置(m)": "{:.1f}",
            "光栅时间差(s)": "{:+.3f}",
            "抓拍时刻光栅里程差(m)": "{:+.1f}",
            "GPS辅助时间差(s)": "{:+.3f}",
            "光栅-GPS时间差(s)": "{:+.3f}",
            "抓拍时刻GPS里程差(m)": "{:+.1f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

st.subheader("相邻真值ID重叠审计")
st.dataframe(overlaps, use_container_width=True, hide_index=True)
if (overlaps["overlap_seconds"] > 60).any():
    st.error("检测到超过60秒的包含型重叠：后续不能只放宽 max_overlap_seconds，必须做重叠ID消解和区间裁剪。")
elif (overlaps["overlap_seconds"] > 0).any():
    st.warning("检测到短重叠：后续拼接需要选择切换点并去除重复时间。")

with st.expander("本阶段口径", expanded=True):
    st.markdown(
        """
- 人工目视ID是身份真值；本页面不重新通过GPS选择ID。
- direction=2 时优先使用 `gantry_meta.cross_lo/cross_hi` 中心作为抓拍位置；当前中心约为名义卡口里程 `+22.5m`。
- “光栅时间差”定义为：目视真值ID最接近抓拍位置的时刻减去卡口抓拍时刻。
- “抓拍时刻光栅里程差”定义为：抓拍时刻光栅里程减去抓拍位置。
- “光栅-GPS时间差”定义为：光栅到达抓拍位置的时刻减去GPS到达同一位置的时刻；正值表示光栅晚于GPS，负值表示光栅早于GPS。
- GPS只作为辅助曲线和辅助时间差，不进入任何综合得分。
        """
    )

st.divider()
st.header("第二部分：去除 #2 后的完整链路修复")
st.caption(
    "当前认定链路为 #1 → 光栅缺失段 → #3。原始三轨迹分析保留在上方；"
    "本区域不再把 #2 纳入目标车链路。"
)

report = complete_chain.report
c1, c2, c3, c4 = st.columns(4)
c1.metric("保留的观测ID", "#1 + #3")
c2.metric("缺失时长", f"{report['gap_seconds']:.1f}s")
c3.metric("缺失距离", f"{report['gap_distance_m']:.0f}m")
c4.metric("端点平均速度", f"{report['baseline_speed_kmh']:.1f}km/h")

st.info(
    "两种修复同时展示：灰色点线是只连接 #1 末端与 #3 首端的独立基线；"
    "黄色虚线显式通过 KKJK-24 的抓拍时空点，是当前建议的完整链。"
)
st.warning(
    "KKJK-24 被用于构造黄色链路，因此其 0 秒误差是约束结果，不是独立验证成绩。"
    "KKJK-27、KKJK-23、KKJK-21 才可用于独立对照。插值段仅表示最简时空补全，"
    "不能据此推断真实瞬时速度或换道行为。"
)

st.plotly_chart(
    complete_chain.figure,
    use_container_width=True,
    key="phase1_0711_complete_chain",
)

comparison = complete_chain.checkpoint_comparison.copy()
comparison["预测过卡时间"] = pd.to_datetime(
    comparison["predicted_crossing_time_ms"], unit="ms", utc=True
).dt.tz_convert("Asia/Shanghai").dt.strftime("%H:%M:%S.%f").str[:-3]
comparison["证据口径"] = comparison["evidence_role"].map(
    {
        "construction_anchor_not_independent_validation": "构造锚点（非独立验证）",
        "independent_comparison": "独立对照",
    }
)
comparison["点来源"] = comparison["predicted_point_source"].map(
    {
        "observed_raster": "光栅观测",
        "interpolated": "插值",
        "checkpoint_anchor": "卡口锚点",
    }
)
comparison_display = comparison.rename(
    columns={
        "method": "修复方法",
        "gantry_key": "卡口",
        "capture_time": "抓拍时间",
        "capture_mileage": "前22m抓拍位置(m)",
        "time_error_s": "链路-抓拍时间差(s)",
        "predicted_mileage_error_m": "预测位置残差(m)",
        "gps_time_error_s": "GPS-抓拍时间差(s)",
        "chain_gps_time_difference_s": "链路-GPS时间差(s)",
    }
)[
    [
        "修复方法",
        "卡口",
        "抓拍时间",
        "前22m抓拍位置(m)",
        "预测过卡时间",
        "链路-抓拍时间差(s)",
        "预测位置残差(m)",
        "点来源",
        "GPS-抓拍时间差(s)",
        "链路-GPS时间差(s)",
        "证据口径",
    ]
]
st.subheader("完整链路逐卡口对比")
st.dataframe(
    comparison_display.style.format(
        {
            "前22m抓拍位置(m)": "{:.1f}",
            "链路-抓拍时间差(s)": "{:+.3f}",
            "预测位置残差(m)": "{:+.1f}",
            "GPS-抓拍时间差(s)": "{:+.3f}",
            "链路-GPS时间差(s)": "{:+.3f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

with st.expander("插值修复口径与限制", expanded=True):
    st.markdown(
        f"""
- 纳入链路：`730643489332727808`（#1）和 `730644633534664704`（#3）。
- 暂时排除：`730643426409779200`（#2）；它保留在上方原始诊断中，便于追溯。
- #1→#3 缺口为 {report['gap_seconds']:.1f}s / {report['gap_distance_m']:.0f}m；端点线性基线速度为 {report['baseline_speed_kmh']:.1f}km/h。
- KKJK-24 约束插值的两段平均速度分别为 {report['anchor_left_speed_kmh']:.1f}km/h 和 {report['anchor_right_speed_kmh']:.1f}km/h。
- GPS只作辅助目视和时间差对照，不参与ID判定，也不参与本次插值计算。
- 后续若要训练树模型，建议同时保留 `point_source`，避免把插值点误当成真实传感器观测样本。
        """
    )

st.divider()
st.header("第三部分：随机切割随机森林与独立真值验收")
st.caption(
    "模型按父轨迹分组训练、验证和测试；GPS不进入模型。#2仅作概率诊断，"
    "不属于独立验收的通过/失败条件。"
)

if phase2 is None:
    st.error(f"第二阶段结果加载失败：{phase2_error}")
else:
    quality = phase2.quality_report
    acceptance = phase2.acceptance
    test_metrics = phase2.metrics.loc[phase2.metrics["split"].eq("test")].iloc[0]
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("训练父轨迹", quality["selected_owner_count"])
    p2.metric("边样本", quality["edge_sample_count"])
    p3.metric("测试集PR-AUC", f"{test_metrics['pr_auc']:.3f}")
    p4.metric("工作阈值", f"{phase2.threshold:.3f}")
    p5.metric(
        "#1→#3验收",
        "通过" if acceptance["passed"] else "未通过",
        delta=f"P={acceptance['truth_probability']:.3f}, rank={acceptance['truth_source_rank']}",
    )

    if acceptance["passed"]:
        st.success(
            "#1→#3已被物理候选漏斗召回，随机森林概率超过验证集阈值，"
            "并在#1的候选后继中排名第1。"
        )
    else:
        st.error("#1→#3独立验收未通过；请查看下方门槛明细，不应强制写死该边。")

    st.plotly_chart(
        phase2.figure,
        use_container_width=True,
        key="phase2_random_forest_analysis",
    )

    st.subheader("独立真值验收门槛")
    gate_labels = {
        "candidate_recalled": "#1→#3被候选漏斗召回",
        "predicted_positive": "概率超过验证集阈值",
        "source_rank_is_1": "在#1候选后继中排名第1",
        "selected_edge_is_1_to_3": "最终选择#1→#3",
    }
    gate_table = pd.DataFrame(
        [
            {"验收项": gate_labels[key], "结果": "通过" if value else "未通过"}
            for key, value in acceptance["gates"].items()
        ]
    )
    st.dataframe(gate_table, use_container_width=True, hide_index=True)
    st.info(
        "本表没有设置任何“#2必须被拒绝”的验收项。#2相关边只在诊断表显示，"
        "其预测结果不会改变本次验收结论。"
    )

    diagnostics = phase2.external_diagnostics.copy()
    diagnostics["边"] = diagnostics["source_track_id"].str[-6:] + " → " + diagnostics["target_track_id"].str[-6:]
    diagnostics["角色"] = diagnostics["role"].map(
        {
            "confirmed_positive": "独立真值正边",
            "diagnostic_only_no_gate": "仅诊断（无门槛）",
        }
    )
    diagnostics_display = diagnostics.rename(
        columns={
            "probability": "随机森林概率",
            "predicted_positive": "模型预测为正",
            "checkpoint_abs_time_error_median_s": "卡口时间绝对误差中位数(s)",
            "checkpoint_abs_mileage_error_at_capture_median_m": "抓拍时刻里程绝对误差中位数(m)",
        }
    )[
        [
            "边",
            "角色",
            "随机森林概率",
            "模型预测为正",
            "卡口时间绝对误差中位数(s)",
            "抓拍时刻里程绝对误差中位数(m)",
        ]
    ]
    st.subheader("真实车边概率诊断")
    st.dataframe(
        diagnostics_display.style.format(
            {
                "随机森林概率": "{:.3f}",
                "卡口时间绝对误差中位数(s)": "{:.3f}",
                "抓拍时刻里程绝对误差中位数(m)": "{:.1f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    candidate_display = phase2.external_candidates.head(10).copy()
    candidate_display["候选ID"] = candidate_display["target_track_id"].astype(str)
    candidate_display["是否#3真值"] = candidate_display["候选ID"].eq("730644633534664704")
    candidate_display = candidate_display.rename(
        columns={
            "source_rank": "排名",
            "probability": "随机森林概率",
            "predicted_positive": "超过阈值",
            "gap_time_s_raw": "时间缺口(s)",
            "gap_distance_m_raw": "空间缺口(m)",
            "checkpoint_abs_time_error_median_s": "卡口时间误差中位数(s)",
        }
    )[
        [
            "排名",
            "候选ID",
            "是否#3真值",
            "随机森林概率",
            "超过阈值",
            "时间缺口(s)",
            "空间缺口(m)",
            "卡口时间误差中位数(s)",
        ]
    ]
    st.subheader("#1候选后继排名")
    st.dataframe(
        candidate_display.style.format(
            {
                "随机森林概率": "{:.3f}",
                "时间缺口(s)": "{:.1f}",
                "空间缺口(m)": "{:.1f}",
                "卡口时间误差中位数(s)": "{:.3f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("数据质量与防泄漏审计", expanded=True):
        split_summary = (
            phase2.split_assignments.groupby("split")["parent_track_id"]
            .nunique()
            .rename("父轨迹数")
            .reset_index()
            .rename(columns={"split": "数据集"})
        )
        st.dataframe(split_summary, use_container_width=True, hide_index=True)
        st.markdown(
            f"""
- 方向2数据库轨迹：{quality['database_track_count_direction_2']}条；满足摘要筛选：{quality['summary_eligible_count']}条。
- 最终选取父轨迹：{quality['selected_owner_count']}条；随机切割正边：{quality['positive_edge_count']}条；困难负边：{quality['negative_edge_count']}条。
- 父轨迹跨集合重叠：{quality['owner_split_overlap_count']}；外部真值ID泄漏：{quality['external_truth_id_leakage_count']}。
- 模型特征：{quality['feature_count']}个，其中卡口特征{quality['checkpoint_feature_count']}个、GPS特征{quality['gps_feature_count']}个。
            """
        )

    with st.expander("参数和特征敏感性分析", expanded=False):
        st.markdown("**超参数单因素敏感性**")
        st.dataframe(
            phase2.hyperparameter_sensitivity,
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("**特征组消融**")
        st.dataframe(phase2.ablation, use_container_width=True, hide_index=True)
        st.markdown("**测试集置换重要性**")
        st.dataframe(
            phase2.feature_importance.head(20),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("模型适用边界", expanded=True):
        st.markdown(
            """
- 随机森林替代了人工固定的55%/25%/20%综合得分；模型关系来自分组独立训练数据。
- 卡口特征通过随机切割轨迹上的伪卡口观测训练，并显式加入时间和车道观测误差，不按真实ID写规则。
- GPS完全不进入模型，只保留在第一阶段和完整链路区作辅助目视。
- #1、#2、#3整体从训练、验证、测试数据中排除；本区域是真正的外部案例验收。
- 当前只有一辆人工真值车，验收通过只能证明该案例成功，不能代表跨日期、跨车辆的总体泛化率。
            """
        )
