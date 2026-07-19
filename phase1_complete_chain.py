"""去除重叠轨迹 #2 后，重建 #1 到 #3 的完整光栅轨迹链。

本模块只使用已有 AuditBundle，不修改原数据库。GPS 仅用于图形辅助对照。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from phase1_real_vehicle_audit import AuditBundle, DEFAULT_OUTPUT, _local_times, run_audit


ID_1 = "730643489332727808"
ID_2_EXCLUDED = "730643426409779200"
ID_3 = "730644633534664704"
DEFAULT_CHAIN_OUTPUT = DEFAULT_OUTPUT / "complete_chain"


@dataclass(frozen=True)
class CompleteChainBundle:
    baseline_chain: pd.DataFrame
    anchored_chain: pd.DataFrame
    checkpoint_comparison: pd.DataFrame
    figure: go.Figure
    report: dict[str, Any]


def _observed(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    result = frame.copy()
    result["point_source"] = "observed_raster"
    result["source_segment"] = label
    return result


def _linear_segment(
    start: pd.Series,
    end: pd.Series,
    *,
    step_ms: int,
    label: str,
    include_end: bool = False,
    end_source: str = "interpolated",
) -> pd.DataFrame:
    start_ms, end_ms = int(start["TIME"]), int(end["TIME"])
    if end_ms <= start_ms:
        raise ValueError(f"插值端点时间非递增：{start_ms} -> {end_ms}")
    times = np.arange(start_ms + step_ms, end_ms, step_ms, dtype=np.int64)
    if include_end:
        times = np.append(times, end_ms)
    ratio = (times - start_ms) / (end_ms - start_ms)
    positions = float(start["Tpointno"]) + ratio * (
        float(end["Tpointno"]) - float(start["Tpointno"])
    )
    speed_mps = abs(float(end["Tpointno"]) - float(start["Tpointno"])) / (
        (end_ms - start_ms) / 1000.0
    )
    sources = np.full(len(times), "interpolated", dtype=object)
    if include_end and len(sources):
        sources[-1] = end_source
    return pd.DataFrame(
        {
            "track_id": pd.Series([pd.NA] * len(times), dtype="string"),
            "TIME": times,
            "Tpointno": positions,
            "Speed": speed_mps,
            "Wayno": int(end.get("Wayno", start.get("Wayno", 2))),
            "Direct": int(start.get("Direct", 2)),
            "point_source": sources,
            "source_segment": label,
        }
    )


def _assemble(parts: list[pd.DataFrame], method: str) -> pd.DataFrame:
    chain = pd.concat(parts, ignore_index=True).sort_values("TIME", kind="stable")
    chain = chain.drop_duplicates("TIME", keep="last").reset_index(drop=True)
    chain["reconstruction_method"] = method
    if not chain["TIME"].is_monotonic_increasing:
        raise AssertionError("完整链时间必须严格递增")
    if (chain["TIME"].diff().dropna() <= 0).any():
        raise AssertionError("完整链包含重复或逆序时间")
    return chain


def build_reconstructed_chains(
    audit: AuditBundle, *, step_ms: int = 200
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    first = audit.trajectories[ID_1].sort_values("TIME").reset_index(drop=True)
    third = audit.trajectories[ID_3].sort_values("TIME").reset_index(drop=True)
    start, end = first.iloc[-1], third.iloc[0]
    kk24 = audit.checkpoint_rows.loc[
        audit.checkpoint_rows["gantry_key"].eq("KKJK-24")
    ].iloc[0]
    anchor = pd.Series(
        {
            "TIME": int(kk24["capture_time_ms"]),
            "Tpointno": float(kk24["capture_mileage"]),
            "Wayno": int(kk24["truth_lane"]),
            "Direct": int(audit.truth["direction"]),
        }
    )
    if not (int(start["TIME"]) < int(anchor["TIME"]) < int(end["TIME"])):
        raise ValueError("KKJK-24 抓拍时空点不在 #1 与 #3 的缺失区间内")

    observed_first = _observed(first, "#1_observed")
    observed_third = _observed(third, "#3_observed")
    baseline_gap = _linear_segment(
        start, end, step_ms=step_ms, label="gap_linear_endpoint_baseline"
    )
    baseline = _assemble(
        [observed_first, baseline_gap, observed_third], "endpoint_linear_baseline"
    )

    anchored_left = _linear_segment(
        start,
        anchor,
        step_ms=step_ms,
        label="gap_to_KKJK-24",
        include_end=True,
        end_source="checkpoint_anchor",
    )
    anchored_right = _linear_segment(
        anchor, end, step_ms=step_ms, label="gap_from_KKJK-24"
    )
    anchored = _assemble(
        [observed_first, anchored_left, anchored_right, observed_third],
        "KKJK-24_constrained_piecewise_linear",
    )

    gap_s = (int(end["TIME"]) - int(start["TIME"])) / 1000.0
    gap_m = float(start["Tpointno"]) - float(end["Tpointno"])
    left_s = (int(anchor["TIME"]) - int(start["TIME"])) / 1000.0
    right_s = (int(end["TIME"]) - int(anchor["TIME"])) / 1000.0
    diagnostics = {
        "gap_seconds": gap_s,
        "gap_distance_m": gap_m,
        "baseline_speed_kmh": gap_m / gap_s * 3.6,
        "anchor_left_speed_kmh": (
            float(start["Tpointno"]) - float(anchor["Tpointno"])
        )
        / left_s
        * 3.6,
        "anchor_right_speed_kmh": (
            float(anchor["Tpointno"]) - float(end["Tpointno"])
        )
        / right_s
        * 3.6,
    }
    return baseline, anchored, diagnostics


def _nearest_position_time(chain: pd.DataFrame, mileage: float) -> pd.Series:
    index = (chain["Tpointno"] - float(mileage)).abs().idxmin()
    return chain.loc[index]


def build_checkpoint_comparison(
    audit: AuditBundle, baseline: pd.DataFrame, anchored: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    methods = {
        "端点线性基线": baseline,
        "KKJK-24约束插值": anchored,
    }
    for _, checkpoint in audit.checkpoint_rows.iterrows():
        for method_name, chain in methods.items():
            predicted = _nearest_position_time(chain, float(checkpoint["capture_mileage"]))
            predicted_ms = int(predicted["TIME"])
            capture_ms = int(checkpoint["capture_time_ms"])
            rows.append(
                {
                    "method": method_name,
                    "gantry_key": checkpoint["gantry_key"],
                    "capture_time": checkpoint["capture_time"],
                    "capture_mileage": float(checkpoint["capture_mileage"]),
                    "predicted_crossing_time_ms": predicted_ms,
                    "time_error_s": (predicted_ms - capture_ms) / 1000.0,
                    "predicted_mileage_error_m": float(predicted["Tpointno"])
                    - float(checkpoint["capture_mileage"]),
                    "predicted_point_source": predicted["point_source"],
                    "gps_time_error_s": float(checkpoint["gps_time_error_s"]),
                    "chain_gps_time_difference_s": (
                        predicted_ms - int(checkpoint["gps_predicted_crossing_time_ms"])
                    )
                    / 1000.0,
                    "evidence_role": (
                        "construction_anchor_not_independent_validation"
                        if checkpoint["gantry_key"] == "KKJK-24"
                        and method_name == "KKJK-24约束插值"
                        else "independent_comparison"
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_complete_chain_figure(
    audit: AuditBundle,
    baseline: pd.DataFrame,
    anchored: pd.DataFrame,
    comparison: pd.DataFrame,
) -> go.Figure:
    tz = str(audit.truth.get("timezone", "Asia/Shanghai"))
    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.14,
        subplot_titles=("去除 #2 后的完整时空链", "各卡口预测过卡时间差"),
    )
    first = audit.trajectories[ID_1]
    third = audit.trajectories[ID_3]
    for frame, name, color in (
        (first, f"观测 #1：{ID_1}", "#2563A6"),
        (third, f"观测 #3：{ID_3}", "#7A5195"),
    ):
        fig.add_trace(
            go.Scatter(
                x=_local_times(frame["TIME"], tz),
                y=frame["Tpointno"],
                name=name,
                mode="lines",
                line=dict(color=color, width=3),
                hovertemplate="时间=%{x|%H:%M:%S.%L}<br>里程=%{y:.1f}m<extra></extra>",
            ),
            row=1,
            col=1,
        )
    baseline_gap = baseline.loc[baseline["point_source"].eq("interpolated")]
    anchored_gap = anchored.loc[anchored["point_source"].ne("observed_raster")]
    fig.add_trace(
        go.Scatter(
            x=_local_times(baseline_gap["TIME"], tz),
            y=baseline_gap["Tpointno"],
            name="缺失段：端点线性基线",
            mode="lines",
            line=dict(color="#7B818A", width=3, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=_local_times(anchored_gap["TIME"], tz),
            y=anchored_gap["Tpointno"],
            name="缺失段：KKJK-24约束插值",
            mode="lines",
            line=dict(color="#D18F1B", width=4, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=_local_times(audit.gps_window["timestamp_ms"], tz),
            y=audit.gps_window["mileage"],
            name="GPS辅助（不参与ID判定）",
            mode="lines",
            line=dict(color="#202124", width=2, dash="dot"),
            opacity=0.7,
        ),
        row=1,
        col=1,
    )
    checkpoints = audit.checkpoint_rows
    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(checkpoints["capture_time_ms"], unit="ms", utc=True).dt.tz_convert(tz),
            y=checkpoints["capture_mileage"],
            text=checkpoints["gantry_key"],
            textposition="top center",
            name="卡口抓拍（运动方向前22m）",
            mode="markers+text",
            marker=dict(color="#C43D4D", symbol="diamond", size=12),
            hovertemplate="%{text}<br>抓拍=%{x|%H:%M:%S.%L}<br>位置=%{y:.1f}m<extra></extra>",
        ),
        row=1,
        col=1,
    )
    kk24 = checkpoints.loc[checkpoints["gantry_key"].eq("KKJK-24")]
    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(kk24["capture_time_ms"], unit="ms", utc=True).dt.tz_convert(tz),
            y=kk24["capture_mileage"],
            name="KKJK-24构造锚点",
            mode="markers",
            marker=dict(color="#D18F1B", symbol="star", size=18, line=dict(color="white", width=1)),
        ),
        row=1,
        col=1,
    )
    colors = {"端点线性基线": "#7B818A", "KKJK-24约束插值": "#D18F1B"}
    for method_name, group in comparison.groupby("method", sort=False):
        fig.add_trace(
            go.Bar(
                x=group["gantry_key"],
                y=group["time_error_s"],
                name=method_name,
                marker_color=colors[method_name],
                text=group["time_error_s"].map(lambda value: f"{value:+.3f}s"),
                textposition="outside",
                hovertemplate="卡口=%{x}<br>时间差=%{y:+.3f}s<extra></extra>",
            ),
            row=2,
            col=1,
        )
    fig.add_hline(y=0, line_color="#202124", line_width=1, row=2, col=1)
    fig.update_layout(
        title=dict(
            text="鄂AFQ6518：#1 → 缺失段 → #3 完整链路修复",
            subtitle=dict(text="#2 已排除；实线为观测，虚/点线为插值；GPS仅辅助目视"),
        ),
        barmode="group",
        height=870,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Microsoft YaHei, Arial, sans-serif", color="#202124"),
        legend=dict(orientation="h", y=1.09, x=0),
        margin=dict(l=85, r=35, t=150, b=55),
        hovermode="closest",
    )
    fig.update_yaxes(title_text="道路里程（m）", gridcolor="#E5E7EB", row=1, col=1)
    fig.update_yaxes(title_text="时间差（s）", gridcolor="#E5E7EB", row=2, col=1)
    fig.update_xaxes(gridcolor="#EEF0F2", row=1, col=1)
    fig.update_xaxes(title_text="卡口", row=2, col=1)
    return fig


def _save_static_png(
    audit: AuditBundle,
    baseline: pd.DataFrame,
    anchored: pd.DataFrame,
    comparison: pd.DataFrame,
    output_path: Path,
) -> None:
    tz = str(audit.truth.get("timezone", "Asia/Shanghai"))
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(15, 9), gridspec_kw={"height_ratios": [3, 1]}, constrained_layout=True
    )
    for track_id, color, label in (
        (ID_1, "#2563A6", "观测 #1"),
        (ID_3, "#7A5195", "观测 #3"),
    ):
        frame = audit.trajectories[track_id]
        ax1.plot(_local_times(frame["TIME"], tz), frame["Tpointno"], color=color, linewidth=2.5, label=label)
    base_gap = baseline.loc[baseline["point_source"].eq("interpolated")]
    anchor_gap = anchored.loc[anchored["point_source"].ne("observed_raster")]
    ax1.plot(_local_times(base_gap["TIME"], tz), base_gap["Tpointno"], color="#7B818A", linestyle=":", linewidth=2.5, label="端点线性基线")
    ax1.plot(_local_times(anchor_gap["TIME"], tz), anchor_gap["Tpointno"], color="#D18F1B", linestyle="--", linewidth=3, label="KKJK-24约束插值")
    ax1.plot(_local_times(audit.gps_window["timestamp_ms"], tz), audit.gps_window["mileage"], color="#202124", linestyle=":", alpha=0.65, label="GPS辅助")
    cp = audit.checkpoint_rows
    cp_times = pd.to_datetime(cp["capture_time_ms"], unit="ms", utc=True).dt.tz_convert(tz)
    ax1.scatter(cp_times, cp["capture_mileage"], color="#C43D4D", marker="D", s=55, zorder=5, label="卡口抓拍")
    for x, y, label in zip(cp_times, cp["capture_mileage"], cp["gantry_key"]):
        ax1.annotate(label, (x, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
    ax1.set_title("#1 → 缺失段 → #3 完整链路修复（#2已排除）")
    ax1.set_ylabel("道路里程（m）")
    ax1.grid(alpha=0.25)
    ax1.legend(ncol=3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=tz))

    method_order = ["端点线性基线", "KKJK-24约束插值"]
    checkpoints = list(cp["gantry_key"])
    x = np.arange(len(checkpoints))
    width = 0.36
    for index, method in enumerate(method_order):
        values = comparison.loc[comparison["method"].eq(method)].set_index("gantry_key").loc[checkpoints, "time_error_s"]
        ax2.bar(x + (index - 0.5) * width, values, width, label=method, color=["#7B818A", "#D18F1B"][index])
    ax2.axhline(0, color="#202124", linewidth=1)
    ax2.set_xticks(x, checkpoints)
    ax2.set_ylabel("过卡时间差（s）")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(ncol=2)
    fig.savefig(output_path, dpi=160, facecolor="white")
    plt.close(fig)


def run_complete_chain(
    audit: AuditBundle | None = None,
    *,
    output_dir: str | Path = DEFAULT_CHAIN_OUTPUT,
    write_outputs: bool = True,
) -> CompleteChainBundle:
    if audit is None:
        audit = run_audit(write_outputs=write_outputs)
    baseline, anchored, diagnostics = build_reconstructed_chains(audit)
    comparison = build_checkpoint_comparison(audit, baseline, anchored)
    figure = build_complete_chain_figure(audit, baseline, anchored, comparison)
    report: dict[str, Any] = {
        "status": "complete_chain_reconstruction_visualization_only",
        "included_track_ids": [ID_1, ID_3],
        "excluded_track_id": ID_2_EXCLUDED,
        "excluded_reason": "long_synchronous_overlap_and_spatial_separation_hard_negative",
        "gps_role": "visual_aid_only_not_used_for_matching_or_interpolation",
        "primary_method": "KKJK-24_constrained_piecewise_linear",
        "anchor_warning": "KKJK-24参与构造，不能作为该方法的独立验证点",
        **diagnostics,
        "baseline_interpolated_points": int(baseline["point_source"].eq("interpolated").sum()),
        "anchored_interpolated_points": int(anchored["point_source"].eq("interpolated").sum()),
        "anchored_checkpoint_anchor_points": int(anchored["point_source"].eq("checkpoint_anchor").sum()),
        "time_strictly_increasing": bool(anchored["TIME"].is_monotonic_increasing),
        "direction_monotonic_share": float((anchored["Tpointno"].diff().dropna() <= 0).mean()),
    }
    bundle = CompleteChainBundle(baseline, anchored, comparison, figure, report)
    if write_outputs:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        baseline.to_csv(output / "complete_chain_endpoint_baseline.csv", index=False, encoding="utf-8-sig")
        anchored.to_csv(output / "complete_chain_KKJK24_constrained.csv", index=False, encoding="utf-8-sig")
        comparison.to_csv(output / "complete_chain_checkpoint_comparison.csv", index=False, encoding="utf-8-sig")
        (output / "complete_chain_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        figure.write_html(output / "phase1_complete_chain.html", include_plotlyjs="cdn")
        _save_static_png(audit, baseline, anchored, comparison, output / "phase1_complete_chain.png")
    return bundle


if __name__ == "__main__":
    result = run_complete_chain()
    print(json.dumps(result.report, ensure_ascii=False, indent=2))
