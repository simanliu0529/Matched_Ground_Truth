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
from phase1_real_vehicle_audit import run_audit
from src.random_forest_stitch_scorer import build_random_forest_stitch_scorer
from src.shared_calibration import run_shared_calibration
from src.trajectory_stitching import StitchingConfig

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = r"I:\匹配真值0711\20260710_125600_540s-北京向\20260710_125600_540s-北京向.db"
CHECKPOINT_MAP = ROOT / "试验段卡口IP映射.json"
CALIBRATION_SOURCE = ROOT / "artifacts" / "fragments_slice.pkl"
RF_MODEL_DIR = ROOT / "artifacts" / "0711_tree_stitching" / "random_forest"
RF_REPORT = RF_MODEL_DIR / "phase2_report.json"
RF_DEFAULT_EVIDENCE = RF_MODEL_DIR / "random_forest_checkpoint_evidence_0711.json"
REAL_VEHICLE_PLATE = "鄂AFQ6518"
REAL_VEHICLE_GPS = ROOT / "20260710_gpx_5Hz.csv"
REAL_VEHICLE_TRUTH = ROOT / "real_vehicle_truth_540s_beijing.json"
REAL_VALIDATION_DIR = ROOT / "artifacts" / "540s_real_vehicle_audit"
# 保留公开常量，供现有测试与外部脚本判断第一阶段输入是否齐备。
REAL_VALIDATION_FILES = {"truth": REAL_VEHICLE_TRUTH}


@st.cache_resource(show_spinner="正在加载两个前端共用的验证模型与阈值……")
def shared_calibration():
    # 修改候选分布或概率校准后更新此值，避免前端复用旧模型缓存。
    cache_version = "2026-07-18-relaxed-calibrated-v2"
    _ = cache_version
    return run_shared_calibration(CALIBRATION_SOURCE)


@st.cache_data(show_spinner=False)
def load_random_forest_status() -> dict:
    if not RF_REPORT.exists():
        return {"available": False, "passed": False, "error": "缺少phase2_report.json"}
    report = json.loads(RF_REPORT.read_text(encoding="utf-8"))
    acceptance = report.get("acceptance", {})
    return {
        "available": True,
        "passed": bool(acceptance.get("passed")),
        "acceptance": acceptance,
        "quality_report": report.get("quality_report", {}),
        "raster_only_fallback": report.get("raster_only_fallback", {}),
    }


def chart(figure, *, key: str):
    try:
        st.plotly_chart(figure, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(figure, use_container_width=True, key=key)


@st.cache_resource(show_spinner="正在核验540s人工真值、GPS辅助轨迹与卡口时间差……")
def load_real_vehicle_validation() -> dict:
    """按540s数据库与人工真值实时复算，GPS只作为可视化辅助。"""
    required = [Path(DEFAULT_DB), REAL_VEHICLE_GPS, REAL_VEHICLE_TRUTH]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("缺少真实跑车验证文件：" + "；".join(missing))
    bundle = run_audit(
        db_path=DEFAULT_DB,
        gps_path=REAL_VEHICLE_GPS,
        truth_path=REAL_VEHICLE_TRUTH,
        output_dir=REAL_VALIDATION_DIR,
        write_outputs=False,
    )
    raster = pd.concat(
        [frame.assign(track_id=track_id) for track_id, frame in bundle.trajectories.items()],
        ignore_index=True,
    )
    return {
        "bundle": bundle,
        "report": {"approved_chain": bundle.report["ordered_track_ids"], **bundle.report},
        "raster": raster,
        "checkpoints": bundle.checkpoint_rows,
        "gps_window": bundle.gps_window,
    }


def real_vehicle_validation_checks(data: dict) -> dict[str, bool]:
    """自动证据门禁；通过后仍需用户在前端人工确认。"""
    checkpoints = data["checkpoints"]
    matched = checkpoints[checkpoints["match_status"].eq("matched")]
    missing = checkpoints[checkpoints["match_status"].eq("declared_no_raster_match")]
    return {
        "两条人工真值ID均存在于540s数据库": len(data["bundle"].trajectories) == 2,
        "三次有光栅真值的卡口均完成对应": len(matched) == 3,
        "KKJK-23明确保留为无光栅匹配": (
            len(missing) == 1 and missing.iloc[0]["gantry_key"] == "KKJK-23"
        ),
        "卡口抓拍位置采用前22m交叉区域": checkpoints["capture_position_source"].eq(
            "gantry_meta.cross_center"
        ).all(),
        "GPS未参与轨迹ID判定": data["report"].get("gps_role") == "visual_aid_only_not_used_for_matching",
    }


def real_vehicle_timeline_figure(data: dict) -> go.Figure:
    """将 GPS、光栅轨迹与卡口实际/预测时刻放在同一里程—时间坐标。"""
    return data["bundle"].figure

    raster = data["raster"]
    gps = data["gps_window"]
    checkpoints = data["checkpoints"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pd.to_datetime(gps["timestamp_ms"], unit="ms", utc=True).dt.tz_convert("Asia/Shanghai"),
        y=gps["mileage"], mode="lines", name="GPS轨迹",
        line=dict(color="#202124", width=2, dash="dot"),
        hovertemplate="GPS时间=%{x|%H:%M:%S.%L}<br>GPS里程=%{y:.1f}m<extra></extra>",
    ))
    colors = ["#1f77b4", "#ff8c42", "#7f3c8d"]
    for index, (track_id, frame) in enumerate(raster.groupby("track_id", sort=False)):
        fig.add_trace(go.Scatter(
            x=pd.to_datetime(frame["TIME"], unit="ms", utc=True).dt.tz_convert("Asia/Shanghai"),
            y=frame["Tpointno"], mode="lines", name=f"光栅 {track_id}",
            line=dict(color=colors[index % len(colors)], width=3),
            customdata=frame[["Speed", "Wayno"]],
            hovertemplate=(
                f"光栅ID={track_id}<br>时间=%{{x|%H:%M:%S.%L}}<br>"
                "里程=%{y:.1f}m<br>速度=%{customdata[0]:.2f}m/s<br>车道=%{customdata[1]}<extra></extra>"
            ),
        ))

    actual_times = pd.to_datetime(
        checkpoints["capture_time_ms"], unit="ms", utc=True,
    ).dt.tz_convert("Asia/Shanghai")
    predicted_times = pd.to_datetime(
        checkpoints["predicted_time_ms"], unit="ms", utc=True,
    ).dt.tz_convert("Asia/Shanghai")
    for i, row in checkpoints.reset_index(drop=True).iterrows():
        fig.add_trace(go.Scatter(
            x=[actual_times.iloc[i], predicted_times.iloc[i]],
            y=[row["gantry_mileage"], row["gantry_mileage"]],
            mode="lines", line=dict(color="#c83e4d", width=2, dash="dash"),
            showlegend=False,
            hovertemplate=f"{row['gantry_key']} 时间差={row['time_error_ms']/1000:+.3f}s<extra></extra>",
        ))
    fig.add_trace(go.Scatter(
        x=actual_times, y=checkpoints["gantry_mileage"], mode="markers+text",
        name="卡口抓拍时刻", text=checkpoints["gantry_key"], textposition="top center",
        marker=dict(symbol="diamond", size=12, color="#c83e4d", line=dict(color="white", width=1)),
        customdata=checkpoints[["time_error_ms", "matched_track_id"]],
        hovertemplate=(
            "卡口=%{text}<br>抓拍时间=%{x|%H:%M:%S.%L}<br>里程=%{y:.1f}m"
            "<br>光栅-卡口时间差=%{customdata[0]}ms<br>光栅ID=%{customdata[1]}<extra></extra>"
        ),
    ))
    fig.add_trace(go.Scatter(
        x=predicted_times, y=checkpoints["gantry_mileage"], mode="markers",
        name="光栅预测过卡时刻",
        marker=dict(symbol="circle-open", size=12, color="#c83e4d", line=dict(width=2)),
        hovertemplate="光栅预测时间=%{x|%H:%M:%S.%L}<br>里程=%{y:.1f}m<extra></extra>",
    ))
    fig.update_layout(
        title="鄂AFQ6518：GPS、光栅轨迹与卡口时间对应",
        height=560, hovermode="closest", legend=dict(orientation="h", y=1.13),
        xaxis_title="北京时间（2026-07-10）", yaxis_title="道路里程（m）",
        margin=dict(t=110),
    )
    return fig


def render_real_vehicle_validation(data: dict, *, approved: bool) -> None:
    """真实车验证看板与人工确认门禁。"""
    bundle = data["bundle"]
    checkpoints = data["checkpoints"].copy()
    checks = real_vehicle_validation_checks(data)
    auto_passed = all(checks.values())
    matched = checkpoints[checkpoints["match_status"].eq("matched")]

    st.header("第一阶段：540s人工真值轨迹核验")
    if approved:
        st.success("540s北京向人工真值已确认；全库拼接已解锁。")
    elif auto_passed:
        st.warning("数据结构核验已通过，请人工核对轨迹关系与各卡口时间差后确认。")
    else:
        st.error("540s人工真值证据不完整，全库拼接保持锁定。")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("人工真值轨迹", len(bundle.truth["ordered_track_ids"]))
    m2.metric("有光栅匹配", f"{len(matched)}/4")
    m3.metric("明确无光栅", int(checkpoints["match_status"].ne("matched").sum()))
    m4.metric("最大光栅-抓拍差", f"{matched['track_time_error_s'].abs().max():.3f}s")
    m5.metric("最大光栅-GPS差", f"{matched['raster_gps_time_difference_s'].abs().max():.3f}s")

    chart(bundle.figure, key="real_vehicle_540s_gps_raster_checkpoint")
    st.caption(
        "黑色虚线为GPS辅助轨迹，彩色线为两条人工确认的光栅轨迹；红色菱形为卡口抓拍时刻，"
        "红色空心圆为光栅到达前22m抓拍区域的时刻，黑色×为GPS到达同一位置的时刻。"
        "KKJK-23以紫色×明确标注为‘无光栅匹配’，不强行分配轨迹ID。"
    )

    def format_time(value):
        if pd.isna(value):
            return "—"
        return pd.to_datetime(value, unit="ms", utc=True).tz_convert(
            "Asia/Shanghai"
        ).strftime("%H:%M:%S.%f")[:-3]

    table = pd.DataFrame({
        "卡口": checkpoints["gantry_key"],
        "车道": checkpoints["truth_lane"],
        "抓拍位置(m)": checkpoints["capture_mileage"],
        "卡口抓拍时间": checkpoints["capture_time_ms"].map(format_time),
        "人工真值光栅ID": checkpoints["matched_track_id"].fillna("无光栅匹配"),
        "光栅到达时间": checkpoints["track_predicted_crossing_time_ms"].map(format_time),
        "光栅-抓拍(s)": checkpoints["track_time_error_s"],
        "GPS到达时间": checkpoints["gps_predicted_crossing_time_ms"].map(format_time),
        "GPS-抓拍(s)": checkpoints["gps_time_error_s"],
        "光栅-GPS(s)": checkpoints["raster_gps_time_difference_s"],
        "状态": checkpoints["match_status"].map({
            "matched": "人工真值有光栅匹配",
            "declared_no_raster_match": "人工真值：无光栅匹配",
        }),
    })
    st.dataframe(
        table.style.format({
            "抓拍位置(m)": "{:.1f}", "光栅-抓拍(s)": "{:+.3f}",
            "GPS-抓拍(s)": "{:+.3f}", "光栅-GPS(s)": "{:+.3f}",
        }, na_rep="—"),
        width="stretch", hide_index=True,
    )

    left, right = st.columns([3, 2])
    with left, st.expander("本次核验口径", expanded=True):
        st.markdown("""
1. 轨迹 ID 来自人工目视真值：`730648177826402304 → 730649430316744704`。
2. KKJK-27、KKJK-24属于第一条轨迹，KKJK-21属于第二条轨迹；KKJK-23明确为“无光栅匹配”。
3. 抓拍位置使用数据库 `cross_lo/cross_hi` 中心，对应运动方向卡口前约22m区域。
4. GPS只用于辅助观察时空趋势和时间差，不参与ID判定、模型训练标签或验收放行。
5. 本表时间差是描述性证据，不再用旧版55%/25%/20%人工权重反推真值。
        """)
    with right, st.expander("自动结构检查", expanded=True):
        for label, passed in checks.items():
            st.write(f"{'✅' if passed else '❌'} {label}")

    if not approved:
        confirm = st.checkbox(
            "我已核对两条光栅轨迹、GPS辅助关系、四个卡口及时间差，确认540s人工真值口径。",
            key="real_vehicle_540s_confirmation_checkbox",
            disabled=not auto_passed,
        )
        if st.button(
            "确认540s真值并解锁全库拼接", type="primary",
            disabled=not (auto_passed and confirm),
        ):
            st.session_state["real_vehicle_validation_540s_approved"] = True
            st.rerun()
    elif st.button("撤销540s真值确认并重新锁定"):
        st.session_state["real_vehicle_validation_540s_approved"] = False
        st.session_state.pop("result", None)
        st.rerun()
    return

    report = data["report"]
    checkpoints = data["checkpoints"]
    checks = real_vehicle_validation_checks(data)
    auto_passed = all(checks.values())
    chain = report.get("approved_chain", [])
    max_dt = float(checkpoints["time_error_ms"].abs().max()) / 1000

    st.header("第一阶段：真实跑车验证")
    if approved:
        st.success("鄂AFQ6518 已人工确认通过；全库拼接已解锁。")
    elif auto_passed:
        st.warning("自动证据检查已通过，等待你核对图表和卡口时间差后人工确认。")
    else:
        st.error("真实跑车证据未通过自动门禁，全库拼接保持锁定。")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("识别光栅段", len(chain))
    m2.metric("卡口匹配", f"{checkpoints['match_status'].eq('matched').sum()}/{len(checkpoints)}")
    m3.metric("最大卡口时间差", f"{max_dt:.3f}s")
    m4.metric("后继领先幅度", f"{float(report.get('successor_margin') or 0):.3f}")
    m5.metric("第二段后领先幅度", f"{float(data['after_second_report'].get('successor_margin') or 0):.4f}")

    chart(real_vehicle_timeline_figure(data), key="real_vehicle_gps_raster_checkpoint")
    st.caption(
        "虚线黑色为 GPS，蓝/橙线为两段光栅轨迹；红色实心菱形是卡口抓拍时刻，"
        "红色空心圆是光栅预测过卡时刻，二者之间的红色虚线长度表示时间差。"
    )

    table = checkpoints[[
        "gantry_key", "gantry_mileage", "capture_time_ms", "predicted_time_ms",
        "time_error_ms", "matched_track_id", "match_status",
    ]].copy()
    table["卡口抓拍时间"] = pd.to_datetime(
        table["capture_time_ms"], unit="ms", utc=True,
    ).dt.tz_convert("Asia/Shanghai").dt.strftime("%H:%M:%S.%f").str[:-3]
    table["光栅预测时间"] = pd.to_datetime(
        table["predicted_time_ms"], unit="ms", utc=True,
    ).dt.tz_convert("Asia/Shanghai").dt.strftime("%H:%M:%S.%f").str[:-3]
    table["时间差(s)"] = table["time_error_ms"] / 1000
    table = table.rename(columns={
        "gantry_key": "卡口", "gantry_mileage": "卡口里程(m)",
        "matched_track_id": "对应光栅ID", "match_status": "状态",
    })[["卡口", "卡口里程(m)", "卡口抓拍时间", "光栅预测时间", "时间差(s)", "对应光栅ID", "状态"]]
    st.dataframe(
        table.style.format({"卡口里程(m)": "{:.1f}", "时间差(s)": "{:+.3f}"}),
        width="stretch", hide_index=True,
    )

    left, right = st.columns([3, 2])
    with left, st.expander("旧版GPS加权验证逻辑（仅历史对照）", expanded=False):
        st.warning(
            "下列70%/30%和55%/25%/20%是旧版验证产物的历史口径，"
            "不再用于本次随机森林全库拼接。随机森林的参数依据、阈值和特征敏感性"
            "请以前端第三部分及phase2报告为准。"
        )
        st.markdown("""
1. **初始召回不使用数据库自动标签。** GPS 点按 `±300 ms、±100 m` 搜索同方向光栅候选；卡口按 `±10 s` 和方向相关里程窗口补召回。
2. **初始光栅排序。** `初始得分 = 70% GPS 对齐 + 30% 卡口一致性`，得到第一段光栅 ID。
3. **宽松时空候选。** 仅排除明显反向、超过重叠容差、超过最大时间窗、方向不符或物理速度不可能的候选；距离和车道差不直接决定身份。
4. **相似度主导后继排序。** `综合得分 = 55% 轨迹相似度 + 25% GPS 对齐 + 20% 卡口一致性`。卡口最近点必须在 50 m 内才计为支持。
5. **拒绝机制。** Top-1 必须领先第二名至少 `0.05`；否则停止，不强行拼接。第一段的正确后继领先 `0.077`，第二段之后仅领先 `0.00046`，所以链在第二段结束。
6. **卡口闭环。** 最终链的每个卡口都必须能对应到具体光栅 ID，且预测过卡时间与车牌抓拍时间差不超过 10 秒。
        """)
    with right, st.expander("自动门禁检查", expanded=True):
        for label, passed in checks.items():
            st.write(f"{'✅' if passed else '❌'} {label}")
        st.caption("数据库现有标签均为自动交集标签，本验证没有把它们当人工真值。")

    if not approved:
        confirm = st.checkbox(
            "我已核对 GPS、两段光栅轨迹和四个卡口时间差，同意将本次结果作为全库拼接前置验证。",
            key="real_vehicle_confirmation_checkbox",
            disabled=not auto_passed,
        )
        if st.button(
            "确认验证通过并解锁全库拼接", type="primary",
            disabled=not (auto_passed and confirm),
        ):
            st.session_state["real_vehicle_validation_approved"] = True
            st.rerun()
    elif st.button("撤销确认并重新锁定全库拼接"):
        st.session_state["real_vehicle_validation_approved"] = False
        st.session_state.pop("result", None)
        st.rerun()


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
            level = str(event.get("validation_level", event.get("source", "unknown")))
            source_text = (
                "真实抓拍/人工确认" if level in {"manual", "human_confirmed", "confirmed"}
                else "自动关联（仅供诊断）"
            )
            rows.append({
                "TIME": event["time_ms"], "Tpointno": event["mileage"],
                "_checkpoint_label": event["label"],
                "_checkpoint_milepost": str(event["mileage"]),
                "_checkpoint_source": source_text,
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
    validation_approved = bool(state.get("real_vehicle_validation_540s_approved", False))
    rf_stitching_approved = bool(state.get("rf_stitching_approved", False))
    rf_status = load_random_forest_status()
    try:
        validation_data = load_real_vehicle_validation()
        validation_error = None
        validation_auto_passed = all(real_vehicle_validation_checks(validation_data).values())
    except (FileNotFoundError, ValueError, KeyError, pd.errors.ParserError) as exc:
        validation_data = None
        validation_error = str(exc)
        validation_auto_passed = False

    with st.sidebar:
        st.header("流程门禁")
        if validation_approved:
            st.success("第一阶段已确认：全库拼接已解锁")
        elif validation_auto_passed:
            st.warning("第一阶段待人工确认")
        else:
            st.error("第一阶段验证未通过")

        st.divider()
        st.header("第二阶段：全库拼接")
        st.header("数据源")
        db_path = st.text_input("数据库路径", value=str(DEFAULT_DB))
        direction = st.selectbox("行驶方向", [2, 1],
                                 format_func=lambda x: {1: "港澳向", 2: "北京向"}[x])
        scoring_model = st.selectbox(
            "拼接评分模型",
            ["random_forest", "legacy_shared"],
            format_func=lambda value: {
                "random_forest": "卡口感知随机森林（推荐）",
                "legacy_shared": "旧共享模型（对照）",
            }[value],
        )
        checkpoint_evidence_path = st.text_input(
            "独立卡口证据文件（可选）",
            value=str(RF_DEFAULT_EVIDENCE) if scoring_model == "random_forest" else "",
            disabled=scoring_model != "random_forest",
            help="JSON按源轨迹ID提供未来卡口抓拍；没有证据的边自动使用纯光栅随机森林。",
        )
        if scoring_model == "random_forest":
            if rf_status.get("available") and rf_status.get("passed"):
                acceptance = rf_status["acceptance"]
                st.success(
                    "随机森林外部真值已通过："
                    f"P={acceptance['truth_probability']:.3f}，"
                    f"阈值={acceptance['threshold']:.3f}，"
                    f"排名={acceptance['truth_source_rank']}"
                )
                if not rf_stitching_approved:
                    rf_acknowledged = st.checkbox(
                        "我已知晓：当前仅一辆外部真值；无独立卡口时会使用纯光栅降级模型。",
                        key="rf_stitching_risk_acknowledged",
                    )
                    if st.button(
                        "确认风险并解锁随机森林拼接",
                        disabled=not rf_acknowledged,
                    ):
                        state["rf_stitching_approved"] = True
                        st.rerun()
                elif st.button("重新锁定随机森林拼接"):
                    state["rf_stitching_approved"] = False
                    for key in ("result", "trajectories", "mapping", "unsaved"):
                        state.pop(key, None)
                    st.rerun()
            else:
                st.error("随机森林产物缺失或外部真值验收未通过")
        load_all = st.checkbox("加载全部轨迹", value=True)
        if not load_all:
            max_tracks = st.slider("最大轨迹数", 10, 500, 100)

        st.divider()
        st.header("参数")
        n_train = st.slider("训练用轨迹数", 50, 500, 200)
        n_pieces = st.slider("每段切分数", 2, 5, 3)
        gap_s = st.slider("段间间隙 (s)", 5, 60, 10)
        candidate_policy = st.selectbox(
            "候选策略", ["relaxed", "strict"],
            format_func=lambda x: {"relaxed": "宽松召回（推荐）", "strict": "历史严格筛选"}[x],
        )
        max_gap = st.slider("拼接最大间隔 (s)", 0, 1800, 600 if candidate_policy == "relaxed" else 30)
        overlap_tolerance = st.slider("边界重叠容差 (s)", 0.0, 2.0, 0.5, 0.1)
        min_margin = st.slider("Top-1 最小领先幅度", 0.0, 0.30, 0.02, 0.01)
        mutual_best = st.checkbox("要求相互最佳匹配", value=True)
        checkpoints = load_checkpoints(CHECKPOINT_MAP, direction)
        st.caption(f"自动读取卡口：{len(checkpoints)} 个（{CHECKPOINT_MAP.name}）")
        min_pts = st.slider("最少点数", 10, 100, 20)
        validation_gate_passed = bool(
            validation_approved
            or (
                scoring_model == "random_forest"
                and rf_status.get("available")
                and rf_status.get("passed")
                and rf_stitching_approved
            )
        )
        validation_scope_matches = (
            direction == 2
            if scoring_model == "random_forest"
            else (
                direction == 2
                and Path(db_path).resolve() == Path(DEFAULT_DB).resolve()
            )
        )
        run_disabled_reason = None
        if not validation_gate_passed:
            run_disabled_reason = "随机森林验收或旧版人工门禁尚未通过。"
        elif not validation_scope_matches:
            run_disabled_reason = "当前模型仅验证了北京向（direction=2）；其他方向需重新训练与验收。"
        run_btn = st.button(
            "加载并拼接其他轨迹", type="primary",
            disabled=bool(run_disabled_reason), help=run_disabled_reason,
        )

    if validation_data is None:
        st.header("第一阶段：真实跑车验证")
        if not validation_gate_passed:
            st.error(validation_error or "无法读取真实跑车验证结果。")
            st.info("全库拼接保持锁定；请先生成完整验证结果。")
            st.stop()
        st.warning("旧版GPS验证文件不可用；当前页面仅使用已通过验收的随机森林门禁。")
    else:
        render_real_vehicle_validation(validation_data, approved=validation_approved)
    if not validation_gate_passed:
        st.info("第二阶段尚未解锁：请选择已通过外部真值验收的随机森林，或完成旧版人工确认。")
        st.stop()

    if scoring_model == "random_forest" and not validation_approved:
        st.success("第二阶段由随机森林外部真值验收结果解锁；无需复用旧版GPS加权确认门禁。")

    st.divider()
    st.header("第二阶段：其他轨迹拼接")
    st.caption("该阶段使用共享模型与阈值处理全库轨迹；真实跑车验证结果不会混入模型训练标签。")
    if not validation_scope_matches:
        st.warning("当前选择超出鄂AFQ6518验证范围。请切回已验证的北京向数据库，或先为新数据重新做真实车验证。")

    if run_btn:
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

        config = StitchingConfig(
            max_gap_seconds=float(max_gap), max_gap_distance_m=5000.0,
            allowed_lane_delta=2, candidate_policy=candidate_policy,
            max_time_overlap_seconds=float(overlap_tolerance),
            min_similarity_margin=float(min_margin),
            require_mutual_best=mutual_best, max_successors_per_node=1,
        )
        status.write("训练并拼接...")
        model_metadata = {}
        if scoring_model == "random_forest":
            status.write("加载卡口感知随机森林与纯光栅降级模型...")
            scorer, rf_report, model_metadata = build_random_forest_stitch_scorer(
                trajectories,
                config,
                model_dir=RF_MODEL_DIR,
                checkpoint_evidence_path=(
                    checkpoint_evidence_path if checkpoint_evidence_path.strip() else None
                ),
            )
            calibration = {
                "scorer": scorer,
                "threshold": 0.5,
                "report": rf_report,
                "metrics": None,
                "settings": None,
            }
        else:
            calibration = shared_calibration()
        result = run_stitching(
            trajectories, config=config,
            n_train_tracks=n_train, n_pieces=n_pieces, gap_s=float(gap_s),
            progress_callback=cb,
            calibration=calibration,
            confirmed_edges=(
                list(zip(
                    validation_data["report"].get("approved_chain", [])[:-1],
                    validation_data["report"].get("approved_chain", [])[1:],
                ))
                if validation_data is not None else []
            ),
            apply_confirmed_anchor=scoring_model != "random_forest",
        )
        result["rf_model_metadata"] = model_metadata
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
        st.info("真实跑车验证已通过。请在侧边栏配置后点击「加载并拼接其他轨迹」。")
        st.stop()

    result = state["result"]
    trajectories = state["trajectories"]
    mapping = state["mapping"]
    chains = rebuild_chains(mapping)
    stitched_chains = result.get("stitched_chains", [c for c in result.get("chains", []) if len(c) > 1])
    scorer = result["scorer"]
    threshold = result["threshold"]
    checkpoint_mileages = checkpoints
    is_random_forest = str(result.get("model_name", "")).startswith(
        "checkpoint_aware_random_forest"
    )

    if is_random_forest:
        st.success(
            "当前全库结果由第二阶段已验收的随机森林生成；"
            "本页540s人工真值链仅用于独立复核和诊断，不按ID强制连边。"
        )
        checks = result.get("regression_checks", [])
        if checks:
            with st.expander("旧版确认链回归诊断（不影响随机森林结果）"):
                st.dataframe(pd.DataFrame(checks), width="stretch", hide_index=True)
    elif result.get("real_vehicle_regression_passed"):
        st.success("第二阶段已复现鄂AFQ6518真实车确认链，下面的其他轨迹拼接结果已通过前置回归门禁。")
    else:
        st.error("第二阶段未复现鄂AFQ6518真实车确认链；其他轨迹结果仅供诊断，不应视为可用拼接。")
        checks = result.get("regression_checks", [])
        if checks:
            st.dataframe(pd.DataFrame(checks), width="stretch", hide_index=True)

    # 统计
    all_tids = set(trajectories.keys())
    stitched_tids = {tid for c in stitched_chains for tid in c}

    col1, col2, col3, col4, col5, col6, col7 = st.columns(7)
    col1.metric("总链数", len(chains))
    col2.metric("多轨迹链", len(stitched_chains))
    col3.metric("已拼接轨迹", f"{len(stitched_tids)}/{len(all_tids)}")
    if is_random_forest:
        metadata = result.get("rf_model_metadata", {})
        col4.metric("评分模型", "随机森林")
        col5.metric("独立卡口源", metadata.get("checkpoint_source_count", 0))
    elif scorer:
        col4.metric("模型置信度", f"{scorer.confidence:.3f}" if scorer.confidence else "规则")
        col5.metric("ML权重", f"{scorer.blend_weight:.3f}" if scorer.blend_weight else "规则")
    col6.metric("边概率阈值", f"{threshold:.3f}")
    anchor_report = result.get("anchor_report", {})
    col7.metric(
        "推理口径",
        "卡口/RF降级" if is_random_forest else (
            "锚点启用" if anchor_report.get("enabled") else "旧模型"
        ),
    )
    if is_random_forest:
        metadata = result.get("rf_model_metadata", {})
        st.caption(
            "随机森林统一决策阈值0.5：有独立卡口证据时使用"
            f"{metadata.get('feature_count_checkpoint', 54)}特征模型"
            f"（原阈值{metadata.get('checkpoint_threshold', 0):.3f}）；"
            "无独立卡口证据时使用"
            f"{metadata.get('feature_count_raster', 48)}特征纯光栅模型"
            f"（原阈值{metadata.get('raster_threshold', 0):.3f}）。"
            "两者按各自验证阈值归一化，未使用GPS。"
        )
        if metadata.get("checkpoint_source_count", 0) == 0:
            fallback_metrics = rf_status.get("raster_only_fallback", {}).get("metrics", [])
            validation_fallback = next(
                (row for row in fallback_metrics if row.get("split") == "validation"),
                {},
            )
            st.warning(
                "当前数据库没有可应用的独立卡口源，本次所有候选边将使用纯光栅降级模型。"
                "这不是卡口感知模型的同等级证据。"
                + (
                    " 降级模型验证集："
                    f"PR-AUC={validation_fallback.get('pr_auc', 0):.3f}，"
                    f"F1={validation_fallback.get('f1', 0):.3f}，"
                    "困难负边误拼率="
                    f"{validation_fallback.get('hard_negative_false_positive_rate', 0):.1%}。"
                    if validation_fallback else ""
                )
            )
    if anchor_report.get("recommended_threshold") is not None:
        st.caption(
            "真实车阈值校准：共享模型阈值 "
            f"{result.get('base_calibration_threshold', threshold):.3f}；"
            f"确认边最低分 {anchor_report['minimum_confirmed_score']:.3f}；"
            f"确认链末端负后继最高分 {anchor_report['maximum_terminal_negative_score']:.3f}；"
            f"全库统一工作阈值 {threshold:.3f}。该阈值对所有轨迹统一生效，不按 ID 强制连边。"
        )
    calibration_metrics = result.get("calibration_metrics") or {}
    if calibration_metrics:
        st.caption(
            "共享验证结果："
            f"准确率 {calibration_metrics['precision']:.1%} · "
            f"召回率 {calibration_metrics['recall']:.1%} · "
            f"F1 {calibration_metrics['f1']:.1%}。"
            "该模型、阈值和验证划分与 8502 验证页面完全相同。"
        )

    tab_viz, tab_diag, tab_stats, tab_edit, tab_all, tab_save = st.tabs(
        ["拼接结果", "筛选漏斗", "卡口与链统计", "链编辑", "全部轨迹", "保存/加载"])

    # === Tab 1: 结果总览 ===
    with tab_viz:
        st.subheader("拼接结果")
        st.caption("单条轨迹会完整保留；多轨迹链按时间顺序展示每个真实拼接断点。")
        with st.expander("雷达图与拼接判断依据"):
            if is_random_forest:
                st.markdown("""
实际拼接先经过时间正序、最大时间间隔、最大空间距离、方向和物理速度等候选漏斗，再由随机森林输出边概率。

- 有独立卡口证据：使用54个特征，包括48个光栅时空/运动学/行为特征和6个卡口一致性特征。
- 无独立卡口证据：自动使用48特征纯光栅随机森林，不伪造卡口输入。
- 两个模型分别使用验证集阈值，并归一到统一的0.5决策尺度。
- GPS不进入模型；雷达图只负责解释光栅连续性，不是另一个加权评分器。
                """)
            else:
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

    # === Tab 2: 候选与相似度漏斗 ===
    with tab_diag:
        st.subheader("候选召回、相似度排名与拒绝原因")
        diagnostics = result.get("diagnostics", {})
        summary = diagnostics.get("summary", {})
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("有效轨迹", summary.get("valid_trajectories", 0))
        d2.metric("物理候选", summary.get("physical_candidates", 0))
        d3.metric("已评分边", summary.get("similarity_scored", 0))
        d4.metric("进入拼接图", summary.get("graph_edges", 0))
        left, right = st.columns(2)
        with left:
            st.markdown("候选物理筛选")
            candidate_counts = diagnostics.get("candidate_reason_counts", {})
            st.dataframe(
                pd.DataFrame([{"结果/原因": key, "数量": value} for key, value in candidate_counts.items()]),
                width="stretch", hide_index=True,
            )
        with right:
            st.markdown("相似度与拒绝机制")
            edge_counts = diagnostics.get("edge_reason_counts", {})
            st.dataframe(
                pd.DataFrame([{"结果/原因": key, "数量": value} for key, value in edge_counts.items()]),
                width="stretch", hide_index=True,
            )
        edge_rows = diagnostics.get("edge_rows", [])
        if edge_rows:
            edge_frame = pd.DataFrame(edge_rows).sort_values(["source", "source_rank"])
            st.dataframe(edge_frame, width="stretch", hide_index=True)
        rf_audit = result.get("rf_edge_audit")
        if is_random_forest and isinstance(rf_audit, pd.DataFrame) and not rf_audit.empty:
            st.subheader("随机森林逐边评分模式")
            mode_counts = (
                rf_audit["rf_mode"].value_counts().rename_axis("模式").rename("边数").reset_index()
            )
            st.dataframe(mode_counts, width="stretch", hide_index=True)
            st.caption(
                "checkpoint_aware表示该源轨迹具有独立卡口证据；"
                "raster_only_fallback表示该边没有独立卡口证据，已安全降级。"
            )
            st.dataframe(
                rf_audit[
                    [
                        "source", "target", "rf_mode", "raw_probability",
                        "model_threshold", "normalized_score", "checkpoint_count",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )

    # === Tab 3: 卡口覆盖及拼接变化 ===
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
