"""第一阶段：独立绘制人工真值光栅轨迹、GPS 与卡口时空对应。

GPS 只作为辅助目视图层，不参与轨迹 ID 判定、评分或验收。
数据库始终以 SQLite 只读 URI 打开。
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parent
DEFAULT_DB = Path(
    r"I:\匹配真值0711\20260710_123500_600s-北京向\20260710_123500_600s-北京向.db"
)
DEFAULT_GPS = ROOT / "20260710_gpx_5Hz.csv"
DEFAULT_TRUTH = ROOT / "real_vehicle_truth_0711.json"
DEFAULT_OUTPUT = ROOT / "artifacts" / "0711_tree_stitching" / "audit"

TRACK_COLORS = {
    "730643489332727808": "#2563A6",
    "730643426409779200": "#E07A2D",
    "730644633534664704": "#7A5195",
}


@dataclass(frozen=True)
class AuditBundle:
    truth: dict[str, Any]
    trajectories: dict[str, pd.DataFrame]
    gps_window: pd.DataFrame
    checkpoint_rows: pd.DataFrame
    overlap_rows: pd.DataFrame
    track_summary: pd.DataFrame
    figure: go.Figure
    report: dict[str, Any]


def _connect_read_only(db_path: str | Path) -> sqlite3.Connection:
    resolved = Path(db_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"数据库不存在：{resolved}")
    con = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def load_truth(path: str | Path) -> dict[str, Any]:
    truth = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    ids = [str(item) for item in truth.get("ordered_track_ids", [])]
    captures = truth.get("captures", [])
    if not ids or not captures:
        raise ValueError("人工真值必须包含 ordered_track_ids 和 captures")
    capture_ids = [
        str(cap["track_id"])
        for cap in captures
        if cap.get("track_id") not in {None, "", "无光栅匹配"}
    ]
    if list(dict.fromkeys(capture_ids)) != ids:
        raise ValueError("卡口首次出现的唯一ID顺序必须与 ordered_track_ids 完全一致")
    return truth


def capture_position(
    *,
    gantry_mileage: float,
    direction: int,
    offset_m: float,
    cross_lo: float | None = None,
    cross_hi: float | None = None,
) -> tuple[float, str]:
    """返回抓拍位置；优先使用数据库卡口交叉区间中心。"""
    if cross_lo is not None and cross_hi is not None:
        return (float(cross_lo) + float(cross_hi)) / 2.0, "gantry_meta.cross_center"
    # 本项目 direction=2 的里程沿运动方向递减，卡口前方对应更大的里程。
    sign = 1.0 if int(direction) == 2 else -1.0
    return float(gantry_mileage) + sign * float(offset_m), "directional_offset"


def _to_epoch_ms(value: str, timezone_name: str) -> int:
    local = datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f").replace(
        tzinfo=ZoneInfo(timezone_name)
    )
    return int(round(local.timestamp() * 1000))


def _local_times(values: Iterable[int | float], timezone_name: str) -> pd.Series:
    return pd.to_datetime(pd.Series(values), unit="ms", utc=True).dt.tz_convert(timezone_name)


def load_true_trajectories(
    db_path: str | Path, ordered_track_ids: list[str], direction: int
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, dict[str, Any]]]:
    placeholders = ",".join("?" for _ in ordered_track_ids)
    with _connect_read_only(db_path) as con:
        points = pd.read_sql_query(
            "SELECT track_id,time_ms,mileage,speed,lane,direction "
            f"FROM fiber_points WHERE direction=? AND track_id IN ({placeholders}) "
            "ORDER BY track_id,time_ms",
            con,
            params=(direction, *ordered_track_ids),
            dtype={"track_id": "string"},
        )
        summaries = pd.read_sql_query(
            "SELECT track_id,direction,t_start_ms,t_end_ms,mileage_min,mileage_max,"
            "point_count,avg_speed FROM tracks WHERE direction=? "
            f"AND track_id IN ({placeholders})",
            con,
            params=(direction, *ordered_track_ids),
            dtype={"track_id": "string"},
        )
        meta_rows = con.execute(
            "SELECT gantry_key,direction,gantry_mileage,cross_lo,cross_hi "
            "FROM gantry_meta WHERE direction=?",
            (direction,),
        ).fetchall()
    found = set(points["track_id"].astype(str))
    missing = [track_id for track_id in ordered_track_ids if track_id not in found]
    if missing:
        raise ValueError(f"数据库缺少人工真值轨迹：{missing}")
    trajectories = {
        track_id: frame.rename(
            columns={
                "time_ms": "TIME",
                "mileage": "Tpointno",
                "speed": "Speed",
                "lane": "Wayno",
                "direction": "Direct",
            }
        ).reset_index(drop=True)
        for track_id, frame in points.groupby(points["track_id"].astype(str), sort=False)
    }
    trajectories = {track_id: trajectories[track_id] for track_id in ordered_track_ids}
    meta = {str(row["gantry_key"]): dict(row) for row in meta_rows}
    summaries["track_id"] = summaries["track_id"].astype(str)
    summaries["order"] = summaries["track_id"].map(
        {track_id: index + 1 for index, track_id in enumerate(ordered_track_ids)}
    )
    summaries = summaries.sort_values("order").reset_index(drop=True)
    return trajectories, summaries, meta


def load_gps(path: str | Path, start_ms: int, end_ms: int) -> pd.DataFrame:
    gps = pd.read_csv(path)
    required = {"timestamp_ms", "mileage"}
    missing = required.difference(gps.columns)
    if missing:
        raise ValueError(f"GPS缺少字段：{sorted(missing)}")
    gps = gps[
        (pd.to_numeric(gps["mileage"], errors="coerce") > 1_000_000)
        & (gps["timestamp_ms"] >= start_ms - 10_000)
        & (gps["timestamp_ms"] <= end_ms + 10_000)
    ].copy()
    return gps.sort_values("timestamp_ms").drop_duplicates("timestamp_ms").reset_index(drop=True)


def _nearest_row(frame: pd.DataFrame, column: str, value: float) -> pd.Series:
    index = (pd.to_numeric(frame[column], errors="coerce") - value).abs().idxmin()
    return frame.loc[index]


def build_checkpoint_correspondence(
    truth: dict[str, Any],
    trajectories: dict[str, pd.DataFrame],
    gps: pd.DataFrame,
    gantry_meta: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    timezone_name = str(truth.get("timezone", "Asia/Shanghai"))
    direction = int(truth["direction"])
    offset_m = float(truth.get("checkpoint_capture_offset_m", 22.0))
    rows: list[dict[str, Any]] = []
    for capture in truth["captures"]:
        gantry_key = str(capture["gantry_key"])
        raw_track_id = capture.get("track_id")
        has_raster_match = raw_track_id not in {None, "", "无光栅匹配"}
        track_id = str(raw_track_id) if has_raster_match else None
        meta = gantry_meta.get(gantry_key)
        if meta is None:
            raise ValueError(f"gantry_meta 中缺少 {gantry_key}")
        capture_time_ms = _to_epoch_ms(str(capture["capture_time"]), timezone_name)
        target_mileage, position_source = capture_position(
            gantry_mileage=float(meta["gantry_mileage"]),
            direction=direction,
            offset_m=offset_m,
            cross_lo=float(meta["cross_lo"]) if meta["cross_lo"] is not None else None,
            cross_hi=float(meta["cross_hi"]) if meta["cross_hi"] is not None else None,
        )
        trajectory = trajectories[track_id] if track_id is not None else None
        at_capture = _nearest_row(trajectory, "TIME", capture_time_ms) if trajectory is not None else None
        at_crossing = _nearest_row(trajectory, "Tpointno", target_mileage) if trajectory is not None else None

        gps_local = gps[
            (gps["timestamp_ms"] >= capture_time_ms - 90_000)
            & (gps["timestamp_ms"] <= capture_time_ms + 90_000)
        ]
        gps_at_capture = _nearest_row(gps_local, "timestamp_ms", capture_time_ms)
        gps_at_crossing = _nearest_row(gps_local, "mileage", target_mileage)

        track_time_error_ms = int(at_crossing["TIME"]) - capture_time_ms if at_crossing is not None else np.nan
        gps_time_error_ms = int(gps_at_crossing["timestamp_ms"]) - capture_time_ms
        raster_gps_time_difference_ms = (
            int(at_crossing["TIME"]) - int(gps_at_crossing["timestamp_ms"])
            if at_crossing is not None else np.nan
        )
        rows.append(
            {
                "gantry_key": gantry_key,
                "capture_time": capture["capture_time"],
                "capture_time_ms": capture_time_ms,
                "truth_lane": int(capture["lane"]),
                "matched_track_id": track_id,
                "match_status": "matched" if has_raster_match else "declared_no_raster_match",
                "gantry_mileage": float(meta["gantry_mileage"]),
                "cross_lo": float(meta["cross_lo"]),
                "cross_hi": float(meta["cross_hi"]),
                "capture_mileage": target_mileage,
                "capture_position_source": position_source,
                "track_nearest_sample_time_ms": int(at_capture["TIME"]) if at_capture is not None else np.nan,
                "track_mileage_at_capture_m": float(at_capture["Tpointno"]) if at_capture is not None else np.nan,
                "track_mileage_error_at_capture_m": float(at_capture["Tpointno"] - target_mileage) if at_capture is not None else np.nan,
                "track_lane_at_capture": int(at_capture["Wayno"]) if at_capture is not None else np.nan,
                "track_lane_delta": int(at_capture["Wayno"]) - int(capture["lane"]) if at_capture is not None else np.nan,
                "track_predicted_crossing_time_ms": int(at_crossing["TIME"]) if at_crossing is not None else np.nan,
                "track_predicted_crossing_mileage_m": float(at_crossing["Tpointno"]) if at_crossing is not None else np.nan,
                "track_crossing_distance_error_m": float(at_crossing["Tpointno"] - target_mileage) if at_crossing is not None else np.nan,
                "track_time_error_ms": track_time_error_ms,
                "track_time_error_s": track_time_error_ms / 1000.0,
                "gps_mileage_at_capture_m": float(gps_at_capture["mileage"]),
                "gps_mileage_error_at_capture_m": float(gps_at_capture["mileage"] - target_mileage),
                "gps_predicted_crossing_time_ms": int(gps_at_crossing["timestamp_ms"]),
                "gps_predicted_crossing_mileage_m": float(gps_at_crossing["mileage"]),
                "gps_time_error_ms": gps_time_error_ms,
                "gps_time_error_s": gps_time_error_ms / 1000.0,
                # 正值表示光栅晚于GPS到达同一抓拍位置，负值表示光栅早于GPS。
                "raster_gps_time_difference_ms": raster_gps_time_difference_ms,
                "raster_gps_time_difference_s": raster_gps_time_difference_ms / 1000.0,
                "within_legacy_10s": bool(has_raster_match and abs(track_time_error_ms) <= 10_000),
                "within_strict_2s": bool(has_raster_match and abs(track_time_error_ms) <= 2_000),
            }
        )
    return pd.DataFrame(rows)


def build_overlap_summary(
    trajectories: dict[str, pd.DataFrame], ordered_track_ids: list[str]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for source_id, target_id in zip(ordered_track_ids, ordered_track_ids[1:]):
        source = trajectories[source_id]
        target = trajectories[target_id]
        overlap_start = max(int(source["TIME"].min()), int(target["TIME"].min()))
        overlap_end = min(int(source["TIME"].max()), int(target["TIME"].max()))
        overlap_ms = max(0, overlap_end - overlap_start)
        joined = source[["TIME", "Tpointno", "Speed", "Wayno"]].merge(
            target[["TIME", "Tpointno", "Speed", "Wayno"]],
            on="TIME",
            suffixes=("_source", "_target"),
        )
        rows.append(
            {
                "source_track_id": source_id,
                "target_track_id": target_id,
                "target_start_minus_source_end_s": (
                    int(target["TIME"].min()) - int(source["TIME"].max())
                ) / 1000.0,
                "overlap_start_ms": overlap_start if overlap_ms else None,
                "overlap_end_ms": overlap_end if overlap_ms else None,
                "overlap_seconds": overlap_ms / 1000.0,
                "synchronized_point_count": int(len(joined)),
                "overlap_mileage_mae_m": (
                    float((joined["Tpointno_source"] - joined["Tpointno_target"]).abs().mean())
                    if not joined.empty
                    else None
                ),
                "overlap_speed_mae_mps": (
                    float((joined["Speed_source"] - joined["Speed_target"]).abs().mean())
                    if not joined.empty
                    else None
                ),
                "overlap_lane_agreement": (
                    float((joined["Wayno_source"] == joined["Wayno_target"]).mean())
                    if not joined.empty
                    else None
                ),
            }
        )
    return pd.DataFrame(rows)


def build_figure(
    truth: dict[str, Any],
    trajectories: dict[str, pd.DataFrame],
    gps: pd.DataFrame,
    checkpoints: pd.DataFrame,
    overlaps: pd.DataFrame,
) -> go.Figure:
    timezone_name = str(truth.get("timezone", "Asia/Shanghai"))
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.16,
        row_heights=[0.72, 0.28],
        subplot_titles=("GPS、人工真值光栅轨迹与卡口时空对应", "各卡口预测过卡时间差"),
    )
    fig.add_trace(
        go.Scatter(
            x=_local_times(gps["timestamp_ms"], timezone_name),
            y=gps["mileage"],
            mode="lines",
            name="GPS轨迹",
            line=dict(color="#202124", width=2, dash="dot"),
            hovertemplate="GPS时间=%{x|%H:%M:%S.%L}<br>GPS里程=%{y:.1f}m<extra></extra>",
        ),
        row=1,
        col=1,
    )
    ordered_ids = [str(item) for item in truth["ordered_track_ids"]]
    fallback_colors = ["#2563A6", "#E07A2D", "#7A5195"]
    for index, track_id in enumerate(ordered_ids):
        frame = trajectories[track_id]
        fig.add_trace(
            go.Scatter(
                x=_local_times(frame["TIME"], timezone_name),
                y=frame["Tpointno"],
                mode="lines",
                name=f"光栅 #{index + 1}（人工真值）：{track_id}",
                line=dict(
                    color=TRACK_COLORS.get(track_id, fallback_colors[index % len(fallback_colors)]),
                    width=3,
                ),
                customdata=frame[["Speed", "Wayno"]],
                hovertemplate=(
                    f"轨迹ID={track_id}<br>时间=%{{x|%H:%M:%S.%L}}<br>"
                    "里程=%{y:.1f}m<br>速度=%{customdata[0]:.2f}m/s"
                    "<br>车道=%{customdata[1]}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    capture_times = _local_times(checkpoints["capture_time_ms"], timezone_name)
    matched = checkpoints[checkpoints["match_status"].eq("matched")].copy()
    matched_capture_times = _local_times(matched["capture_time_ms"], timezone_name)
    track_times = _local_times(matched["track_predicted_crossing_time_ms"], timezone_name)
    gps_times = _local_times(checkpoints["gps_predicted_crossing_time_ms"], timezone_name)
    for index, row in matched.reset_index(drop=True).iterrows():
        fig.add_trace(
            go.Scatter(
                x=[matched_capture_times.iloc[index], track_times.iloc[index]],
                y=[row["capture_mileage"], row["capture_mileage"]],
                mode="lines",
                line=dict(color="#C43D4D", width=2, dash="dash"),
                showlegend=False,
                hovertemplate=(
                    f"{row['gantry_key']} 光栅时间差={row['track_time_error_s']:+.3f}s"
                    "<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=capture_times,
            y=checkpoints["capture_mileage"],
            mode="markers+text",
            name="卡口抓拍时刻",
            text=checkpoints["gantry_key"],
            textposition="top center",
            marker=dict(symbol="diamond", size=12, color="#C43D4D", line=dict(color="white", width=1)),
            customdata=checkpoints[["matched_track_id", "track_mileage_error_at_capture_m"]],
            hovertemplate=(
                "卡口=%{text}<br>抓拍时间=%{x|%H:%M:%S.%L}<br>抓拍位置=%{y:.1f}m"
                "<br>目视ID=%{customdata[0]}<br>抓拍时刻光栅里程差=%{customdata[1]:+.1f}m"
                "<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=track_times,
            y=matched["capture_mileage"],
            mode="markers",
            name="光栅预测过卡时刻",
            marker=dict(symbol="circle-open", size=13, color="#C43D4D", line=dict(width=2)),
            hovertemplate="光栅时间=%{x|%H:%M:%S.%L}<br>抓拍位置=%{y:.1f}m<extra></extra>",
        ),
        row=1,
        col=1,
    )
    missing = checkpoints[checkpoints["match_status"].ne("matched")]
    if not missing.empty:
        fig.add_trace(
            go.Scatter(
                x=_local_times(missing["capture_time_ms"], timezone_name),
                y=missing["capture_mileage"],
                mode="markers",
                name="人工标注：无光栅匹配",
                marker=dict(symbol="x-open", size=15, color="#7A5195", line=dict(width=3)),
                text=missing["gantry_key"],
                hovertemplate="卡口=%{text}<br>抓拍时间=%{x|%H:%M:%S.%L}<br>状态=无光栅匹配<extra></extra>",
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=gps_times,
            y=checkpoints["capture_mileage"],
            mode="markers",
            name="GPS到达抓拍位置（辅助）",
            marker=dict(symbol="x", size=10, color="#202124", line=dict(width=2)),
            hovertemplate="GPS时间=%{x|%H:%M:%S.%L}<br>抓拍位置=%{y:.1f}m<extra></extra>",
        ),
        row=1,
        col=1,
    )

    for _, overlap in overlaps.iterrows():
        if float(overlap["overlap_seconds"]) <= 0:
            continue
        start = _local_times([int(overlap["overlap_start_ms"])], timezone_name).iloc[0]
        end = _local_times([int(overlap["overlap_end_ms"])], timezone_name).iloc[0]
        fig.add_vrect(
            x0=start,
            x1=end,
            fillcolor="#8B8F97",
            opacity=0.12,
            line_width=0,
            annotation_text=f"重叠 {float(overlap['overlap_seconds']):.1f}s",
            annotation_position="top left",
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Bar(
            x=checkpoints["gantry_key"],
            y=checkpoints["track_time_error_s"],
            name="光栅-抓拍时间差",
            marker_color="#C43D4D",
            text=checkpoints["track_time_error_s"].map(lambda value: f"{value:+.3f}s"),
            textposition="outside",
            hovertemplate="卡口=%{x}<br>光栅时间差=%{y:+.3f}s<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=checkpoints["gantry_key"],
            y=checkpoints["raster_gps_time_difference_s"],
            name="光栅-GPS时间差",
            marker_color="#C78B2C",
            text=checkpoints["raster_gps_time_difference_s"].map(
                lambda value: f"{value:+.3f}s"
            ),
            textposition="outside",
            hovertemplate=(
                "卡口=%{x}<br>光栅-GPS时间差=%{y:+.3f}s"
                "<br>正值表示光栅晚于GPS<extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=checkpoints["gantry_key"],
            y=checkpoints["gps_time_error_s"],
            name="GPS-抓拍时间差（辅助）",
            marker_color="#60646C",
            text=checkpoints["gps_time_error_s"].map(lambda value: f"{value:+.3f}s"),
            textposition="outside",
            hovertemplate="卡口=%{x}<br>GPS时间差=%{y:+.3f}s<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0, line_color="#202124", line_width=1, row=2, col=1)
    fig.update_layout(
        title="鄂AFQ6518 第一阶段：人工真值、GPS辅助轨迹与卡口对应",
        title_subtitle_text=(
            "北京向 direction=2；卡口抓拍位置优先采用 cross_lo/cross_hi 中心；GPS不参与ID判定"
        ),
        height=850,
        barmode="group",
        hovermode="closest",
        legend=dict(orientation="h", y=1.08, x=0),
        margin=dict(t=155, l=85, r=35, b=55),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Microsoft YaHei, Arial, sans-serif", color="#202124"),
    )
    fig.update_yaxes(title_text="道路里程（m）", gridcolor="#E5E7EB", row=1, col=1)
    fig.update_xaxes(title_text="北京时间（2026-07-10）", gridcolor="#EEF0F2", row=1, col=1)
    fig.update_yaxes(title_text="时间差（s）", gridcolor="#E5E7EB", zeroline=False, row=2, col=1)
    fig.update_xaxes(title_text="卡口", row=2, col=1)
    return fig


def save_static_png(bundle: AuditBundle, path: str | Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    timezone_name = str(bundle.truth.get("timezone", "Asia/Shanghai"))
    fig, (ax, ax_error) = plt.subplots(
        2, 1, figsize=(16, 9), gridspec_kw={"height_ratios": [3.2, 1]}, constrained_layout=True
    )
    gps_times = _local_times(bundle.gps_window["timestamp_ms"], timezone_name)
    ax.plot(gps_times, bundle.gps_window["mileage"], color="#202124", linestyle=":", linewidth=2, label="GPS辅助轨迹")
    for index, track_id in enumerate(bundle.truth["ordered_track_ids"]):
        frame = bundle.trajectories[str(track_id)]
        ax.plot(
            _local_times(frame["TIME"], timezone_name),
            frame["Tpointno"],
            linewidth=2.5,
            color=TRACK_COLORS.get(str(track_id), ["#2563A6", "#E07A2D", "#7A5195"][index]),
            label=f"目视真值 #{index + 1}：{track_id}",
        )
    for _, overlap in bundle.overlap_rows.iterrows():
        if float(overlap["overlap_seconds"]) > 0:
            start, end = _local_times(
                [int(overlap["overlap_start_ms"]), int(overlap["overlap_end_ms"])], timezone_name
            )
            ax.axvspan(start, end, color="#8B8F97", alpha=0.12)
    capture_times = _local_times(bundle.checkpoint_rows["capture_time_ms"], timezone_name)
    matched = bundle.checkpoint_rows[
        bundle.checkpoint_rows["match_status"].eq("matched")
    ].copy()
    matched_capture_times = _local_times(matched["capture_time_ms"], timezone_name)
    predicted_times = _local_times(
        matched["track_predicted_crossing_time_ms"], timezone_name
    )
    ax.scatter(
        capture_times,
        bundle.checkpoint_rows["capture_mileage"],
        marker="D",
        s=75,
        color="#C43D4D",
        edgecolor="white",
        zorder=5,
        label="卡口抓拍时刻（前22m区域）",
    )
    ax.scatter(
        predicted_times,
        matched["capture_mileage"],
        marker="o",
        s=85,
        facecolor="none",
        edgecolor="#C43D4D",
        linewidth=2,
        zorder=5,
        label="光栅到达抓拍位置",
    )
    for index, row in matched.reset_index(drop=True).iterrows():
        ax.plot(
            [matched_capture_times.iloc[index], predicted_times.iloc[index]],
            [row["capture_mileage"], row["capture_mileage"]],
            color="#C43D4D",
            linestyle="--",
            linewidth=1.5,
        )
        ax.annotate(
            row["gantry_key"],
            (capture_times.iloc[index], row["capture_mileage"]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    ax.set_title("鄂AFQ6518：人工真值光栅轨迹、GPS辅助轨迹与卡口时空对应")
    ax.set_ylabel("道路里程（m）")
    ax.grid(True, color="#E5E7EB", linewidth=0.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, frameon=False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=ZoneInfo(timezone_name)))

    x = np.arange(len(bundle.checkpoint_rows))
    width = 0.25
    ax_error.bar(
        x - width,
        bundle.checkpoint_rows["track_time_error_s"],
        width,
        color="#C43D4D",
        label="光栅-抓拍",
    )
    ax_error.bar(
        x,
        bundle.checkpoint_rows["gps_time_error_s"],
        width,
        color="#60646C",
        label="GPS-抓拍（辅助）",
    )
    ax_error.bar(
        x + width,
        bundle.checkpoint_rows["raster_gps_time_difference_s"],
        width,
        color="#C78B2C",
        label="光栅-GPS",
    )
    ax_error.axhline(0, color="#202124", linewidth=1)
    ax_error.set_xticks(x, bundle.checkpoint_rows["gantry_key"])
    ax_error.set_ylabel("时间差（s）")
    ax_error.set_title("各卡口预测过卡时间差")
    ax_error.grid(True, axis="y", color="#E5E7EB", linewidth=0.8)
    ax_error.legend(frameon=False)
    for container in ax_error.containers:
        ax_error.bar_label(container, fmt="%+.3fs", padding=3, fontsize=9)
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_audit(
    db_path: str | Path = DEFAULT_DB,
    gps_path: str | Path = DEFAULT_GPS,
    truth_path: str | Path = DEFAULT_TRUTH,
    output_dir: str | Path = DEFAULT_OUTPUT,
    *,
    write_outputs: bool = True,
) -> AuditBundle:
    truth = load_truth(truth_path)
    ordered_ids = [str(item) for item in truth["ordered_track_ids"]]
    trajectories, track_summary, gantry_meta = load_true_trajectories(
        db_path, ordered_ids, int(truth["direction"])
    )
    start_ms = min(int(frame["TIME"].min()) for frame in trajectories.values())
    end_ms = max(int(frame["TIME"].max()) for frame in trajectories.values())
    gps_window = load_gps(gps_path, start_ms, end_ms)
    checkpoints = build_checkpoint_correspondence(truth, trajectories, gps_window, gantry_meta)
    overlaps = build_overlap_summary(trajectories, ordered_ids)
    figure = build_figure(truth, trajectories, gps_window, checkpoints, overlaps)
    report = {
        "status": "phase1_visual_audit_only",
        "plate_number": truth["plate_number"],
        "direction": int(truth["direction"]),
        "gps_role": "visual_aid_only_not_used_for_matching",
        "ordered_track_ids": ordered_ids,
        "true_edges": [list(edge) for edge in zip(ordered_ids, ordered_ids[1:])],
        "checkpoint_count": int(len(checkpoints)),
        "legacy_10s_pass_count": int(checkpoints["within_legacy_10s"].sum()),
        "strict_2s_pass_count": int(checkpoints["within_strict_2s"].sum()),
        "max_abs_track_time_error_s": float(checkpoints["track_time_error_s"].abs().max()),
        "max_abs_raster_gps_time_difference_s": float(
            checkpoints["raster_gps_time_difference_s"].abs().max()
        ),
        "overlap_seconds": overlaps[
            ["source_track_id", "target_track_id", "overlap_seconds"]
        ].to_dict(orient="records"),
        "warnings": [
            "两条真值ID存在时间重叠；必须结合同时刻里程差判断，不能仅凭时间重叠否决。",
            "KKJK-23人工真值为无光栅匹配，验收中不得强行分配轨迹ID。",
            "GPS仅用于辅助目视，不参与ID判定或评分。",
        ],
    }
    bundle = AuditBundle(
        truth=truth,
        trajectories=trajectories,
        gps_window=gps_window,
        checkpoint_rows=checkpoints,
        overlap_rows=overlaps,
        track_summary=track_summary,
        figure=figure,
        report=report,
    )
    if write_outputs:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        pd.concat(
            [frame.assign(track_id=track_id) for track_id, frame in trajectories.items()],
            ignore_index=True,
        ).to_csv(output / "human_truth_trajectory_points.csv", index=False, encoding="utf-8-sig")
        gps_window.to_csv(output / "gps_visual_window.csv", index=False, encoding="utf-8-sig")
        checkpoints.to_csv(output / "checkpoint_correspondence.csv", index=False, encoding="utf-8-sig")
        overlaps.to_csv(output / "overlap_summary.csv", index=False, encoding="utf-8-sig")
        track_summary.to_csv(output / "track_summary.csv", index=False, encoding="utf-8-sig")
        (output / "phase1_audit_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        figure.write_html(
            output / "phase1_real_vehicle_timeline.html",
            include_plotlyjs=True,
            full_html=True,
        )
        save_static_png(bundle, output / "phase1_real_vehicle_timeline.png")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--gps", default=str(DEFAULT_GPS))
    parser.add_argument("--truth", default=str(DEFAULT_TRUTH))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    bundle = run_audit(args.db, args.gps, args.truth, args.output)
    print(json.dumps(bundle.report, ensure_ascii=False, indent=2))
    print("\nCHECKPOINT CORRESPONDENCE")
    print(
        bundle.checkpoint_rows[
            [
                "gantry_key",
                "matched_track_id",
                "capture_mileage",
                "track_time_error_s",
                "track_mileage_error_at_capture_m",
                "gps_time_error_s",
                "raster_gps_time_difference_s",
            ]
        ].to_string(index=False)
    )
    print("\nOVERLAP SUMMARY")
    print(bundle.overlap_rows.to_string(index=False))


if __name__ == "__main__":
    main()
