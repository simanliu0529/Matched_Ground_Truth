"""用单车GPS、卡口抓拍和轨迹相似度自主排序光栅后继ID。"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.edge_scorer import make_edge_features, make_edge_similarity_details
from src.ground_truth_validation import interpolate_chain, validate_gps_alignment
from src.shared_calibration import run_shared_calibration
from src.trajectory_stitching import (
    StitchingConfig,
    extract_fragment_profile,
    filter_candidates_by_spatiotemporal,
)


def load_track(con: sqlite3.Connection, track_id: str) -> pd.DataFrame:
    rows = con.execute(
        "SELECT time_ms,mileage,speed,lane,direction FROM fiber_points "
        "WHERE track_id=? ORDER BY time_ms", (track_id,),
    ).fetchall()
    return pd.DataFrame(rows, columns=["TIME", "Tpointno", "Speed", "Wayno", "Direct"])


def gps_metrics(frame: pd.DataFrame, gps: pd.DataFrame) -> dict:
    usable = gps[
        (gps["timestamp_ms"] >= frame["TIME"].min())
        & (gps["timestamp_ms"] <= frame["TIME"].max())
        & (gps["mileage"] > 1_000_000)
    ]
    if len(usable) < 5:
        return {"gps_points": len(usable), "gps_score": 0.0}
    predicted = np.interp(
        frame["TIME"].to_numpy(dtype=float),
        usable["timestamp_ms"].to_numpy(dtype=float), usable["mileage"].to_numpy(dtype=float),
    )
    error = frame["Tpointno"].to_numpy(dtype=float) - predicted
    bias = float(np.median(error))
    residual = error - bias
    residual_mae = float(np.mean(np.abs(residual)))
    raw_mae = float(np.mean(np.abs(error)))
    corridor_ratio = float(np.mean(np.abs(residual) <= 80.0))
    duration_score = min(len(usable) / 300.0, 1.0)  # 5Hz下约1分钟即达到充分覆盖
    # 可容忍几百米道路投影偏差，但不能把数公里恒定错位“去偏差”成高分。
    score = float(
        np.exp(-residual_mae / 120.0)
        * np.exp(-raw_mae / 500.0)
        * (0.4 + 0.6 * corridor_ratio)
        * (0.3 + 0.7 * duration_score)
    )
    return {
        "gps_points": int(len(usable)), "gps_raw_mae_m": raw_mae,
        "gps_median_bias_m": bias, "gps_residual_mae_m": residual_mae,
        "gps_corridor_ratio_80m": corridor_ratio, "gps_score": score,
    }


def capture_metrics(frame: pd.DataFrame, captures: list[dict], gps: pd.DataFrame) -> dict:
    supported = []
    for cap in captures:
        cap_t, cap_m = int(cap["upload_time_ms"]), float(cap["gantry_mileage"])
        if cap_t < frame["TIME"].min() - 10_000 or cap_t > frame["TIME"].max() + 10_000:
            continue
        if cap_m < frame["Tpointno"].min() - 600 or cap_m > frame["Tpointno"].max() + 600:
            continue
        index = int((frame["Tpointno"] - cap_m).abs().idxmin())
        point = frame.loc[index]
        dm_m = float(point["Tpointno"] - cap_m)
        # 卡口是强监督点。轨迹即使在时间窗口内，若其最近点仍与卡口相差
        # 50 m 以上，也不能把该卡口计作这段轨迹的支持证据。
        if abs(dm_m) > 50.0:
            continue
        nearest_gps = gps.iloc[(gps["timestamp_ms"] - cap_t).abs().argmin()]
        dt_ms = int(point["TIME"] - cap_t)
        speed_delta_kmh = abs(float(point["Speed"]) * 3.6 - float(nearest_gps.get("gps_speed_kmh", np.nan)))
        lane_delta = abs(int(point["Wayno"]) - int(cap["head_lane_code"]))
        supported.append({
            "gantry_key": cap["gantry_key"], "dt_ms": dt_ms,
            "dm_m": dm_m,
            "speed_delta_kmh": speed_delta_kmh, "lane_delta": lane_delta,
        })
    if not supported:
        return {"capture_count": 0, "capture_score": 0.0, "capture_details": []}
    individual = [
        np.exp(-abs(row["dt_ms"]) / 7000.0)
        * np.exp(-abs(row["dm_m"]) / 25.0)
        * np.exp(-row["speed_delta_kmh"] / 25.0)
        * np.exp(-row["lane_delta"] / 2.0)
        for row in supported
    ]
    interval_score = 0.0
    if len(supported) >= 2:
        interval_errors = []
        for a, b in zip(supported, supported[1:]):
            interval_errors.append(abs((b["dt_ms"] - a["dt_ms"]) / 1000.0))
        interval_score = float(np.exp(-np.mean(interval_errors) / 5.0))
    score = float(0.7 * np.mean(individual) + 0.3 * interval_score)
    return {"capture_count": len(supported), "capture_score": score, "capture_details": supported}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--gps", required=True)
    parser.add_argument("--plate", required=True)
    parser.add_argument("--source-track", required=True)
    parser.add_argument("--direction", type=int, default=2)
    parser.add_argument("--max-gap-seconds", type=float, default=600.0)
    parser.add_argument("--output", default="artifacts/real_vehicle_validation/gps_successor_ranking.csv")
    args = parser.parse_args()

    gps = pd.read_csv(args.gps)
    valid_gps = gps[gps["mileage"] > 1_000_000].copy()
    valid_gps["gps_speed_kmh"] = np.abs(np.gradient(
        valid_gps["mileage"].to_numpy(dtype=float),
        valid_gps["timestamp_ms"].to_numpy(dtype=float) / 1000.0,
    )) * 3.6
    con = sqlite3.connect(args.db)
    con.row_factory = sqlite3.Row
    captures = [dict(row) for row in con.execute(
        "SELECT gantry_key,upload_time_ms,gantry_mileage,head_lane_code "
        "FROM gantry_events WHERE plate_number=? ORDER BY upload_time_ms", (args.plate,),
    ).fetchall()]

    # 第一阶段完全从GPS走廊和卡口窗口召回初始光栅ID，不依赖已有标签。
    initial_ids: set[str] = set()
    db_min, db_max = con.execute(
        "SELECT MIN(t_start_ms),MAX(t_end_ms) FROM tracks WHERE direction=?", (args.direction,),
    ).fetchone()
    sampled_gps = valid_gps[
        (valid_gps["timestamp_ms"] >= db_min) & (valid_gps["timestamp_ms"] <= db_max)
    ].iloc[::5]
    for point in sampled_gps.itertuples():
        matches = con.execute(
            "SELECT DISTINCT track_id FROM fiber_points WHERE direction=? "
            "AND time_ms BETWEEN ? AND ? AND mileage BETWEEN ? AND ?",
            (args.direction, int(point.timestamp_ms) - 300, int(point.timestamp_ms) + 300,
             float(point.mileage) - 100.0, float(point.mileage) + 100.0),
        ).fetchall()
        initial_ids.update(str(row[0]) for row in matches)
    for cap in captures:
        cap_t, cap_m = int(cap["upload_time_ms"]), float(cap["gantry_mileage"])
        mileage_lo, mileage_hi = (
            (cap_m - 600.0, cap_m + 100.0) if args.direction == 2
            else (cap_m - 100.0, cap_m + 600.0)
        )
        matches = con.execute(
            "SELECT DISTINCT track_id FROM fiber_points WHERE direction=? "
            "AND time_ms BETWEEN ? AND ? AND mileage BETWEEN ? AND ?",
            (args.direction, cap_t - 10_000, cap_t + 10_000, mileage_lo, mileage_hi),
        ).fetchall()
        initial_ids.update(str(row[0]) for row in matches)
    initial_rows = []
    for track_id in initial_ids:
        frame = load_track(con, track_id)
        if frame.empty:
            continue
        gm = gps_metrics(frame, valid_gps)
        cm = capture_metrics(frame, captures, valid_gps)
        initial_rows.append({
            "track_id": track_id,
            "initial_score": 0.70 * gm["gps_score"] + 0.30 * cm["capture_score"],
            "t_start_ms": int(frame["TIME"].min()), "t_end_ms": int(frame["TIME"].max()),
            **{key: value for key, value in gm.items()},
            "capture_count": cm["capture_count"], "capture_score": cm["capture_score"],
            "capture_details": json.dumps(cm["capture_details"], ensure_ascii=False),
        })
    initial_ranking = pd.DataFrame(initial_rows).sort_values("initial_score", ascending=False)

    source = load_track(con, args.source_track)
    source_profile = extract_fragment_profile(source)
    end_ms = int(source["TIME"].iloc[-1])
    summaries = con.execute(
        "SELECT track_id FROM tracks WHERE direction=? AND track_id<>? "
        "AND t_start_ms BETWEEN ? AND ? ORDER BY t_start_ms",
        (args.direction, args.source_track, end_ms - 500, end_ms + int(args.max_gap_seconds * 1000)),
    ).fetchall()
    calibration = run_shared_calibration(Path(__file__).resolve().parent / "artifacts" / "fragments_slice.pkl")
    config = StitchingConfig(
        candidate_policy="relaxed", max_gap_seconds=args.max_gap_seconds,
        max_time_overlap_seconds=0.5, short_gap_uncertainty_seconds=1.0,
    )
    rows = []
    for summary in summaries:
        target_id = str(summary["track_id"])
        target = load_track(con, target_id)
        if target.empty:
            continue
        try:
            target_profile = extract_fragment_profile(target, config)
        except Exception:
            continue
        audit = []
        candidates = filter_candidates_by_spatiotemporal(
            source_profile, [(target_id, target_profile)], config,
            audit_rows=audit, source_id=args.source_track,
        )
        if not candidates:
            continue
        candidate = candidates[0]
        similarity = float(calibration["scorer"].score(source_profile, target_profile, candidate))
        gm = gps_metrics(target, valid_gps)
        cm = capture_metrics(target, captures, valid_gps)
        combined = 0.55 * similarity + 0.25 * gm["gps_score"] + 0.20 * cm["capture_score"]
        rows.append({
            "track_id": target_id, "combined_score": combined, "similarity": similarity,
            "gap_seconds": candidate.gap_seconds, "gap_distance_m": candidate.gap_distance_m,
            **{key: value for key, value in gm.items() if key != "capture_details"},
            "capture_count": cm["capture_count"], "capture_score": cm["capture_score"],
            "capture_details": json.dumps(cm["capture_details"], ensure_ascii=False),
            "similarity_details": json.dumps(
                make_edge_similarity_details(make_edge_features(source_profile, target_profile, candidate)),
                ensure_ascii=False,
            ),
        })
    ranking = pd.DataFrame(rows).sort_values("combined_score", ascending=False)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(output, index=False, encoding="utf-8-sig")
    initial_ranking.to_csv(output.with_name("gps_initial_track_ranking.csv"), index=False, encoding="utf-8-sig")
    report = {
        "plate_number": args.plate,
        "initial_top_track_id": str(initial_ranking.iloc[0]["track_id"]) if not initial_ranking.empty else None,
        "initial_top_score": float(initial_ranking.iloc[0]["initial_score"]) if not initial_ranking.empty else None,
        "initial_margin": float(initial_ranking.iloc[0]["initial_score"] - initial_ranking.iloc[1]["initial_score"]) if len(initial_ranking) > 1 else None,
        "successor_top_track_id": str(ranking.iloc[0]["track_id"]) if not ranking.empty else None,
        "successor_top_score": float(ranking.iloc[0]["combined_score"]) if not ranking.empty else None,
        "successor_margin": float(ranking.iloc[0]["combined_score"] - ranking.iloc[1]["combined_score"]) if len(ranking) > 1 else None,
        "similarity_only_rank": int(ranking["similarity"].rank(method="min", ascending=False).iloc[0]) if not ranking.empty else None,
        "approved_chain": [],
    }
    if (not initial_ranking.empty and not ranking.empty
            and str(initial_ranking.iloc[0]["track_id"]) == args.source_track
            and (report["successor_margin"] is None or report["successor_margin"] >= 0.05)):
        successor_id = str(ranking.iloc[0]["track_id"])
        approved_chain = [args.source_track, successor_id]
        complete, issues = interpolate_chain(
            approved_chain, {args.source_track: source, successor_id: load_track(con, successor_id)},
            max_overlap_ms=500,
        )
        gps_reference = valid_gps.rename(columns={
            "timestamp_ms": "TIME", "mileage": "GPS_MILEAGE",
        })
        report["approved_chain"] = approved_chain
        report["gps_alignment"] = validate_gps_alignment(complete, gps_reference)
        report["interpolation_issues"] = issues
        complete.to_csv(output.with_name(f"{output.stem}_approved_complete_trajectory.csv"), index=False, encoding="utf-8-sig")
        checkpoint_rows = []
        for cap in captures:
            nearest = int((complete["Tpointno"] - float(cap["gantry_mileage"])).abs().idxmin())
            predicted_time = int(complete.loc[nearest, "TIME"])
            checkpoint_rows.append({
                "plate_number": args.plate, "gantry_key": cap["gantry_key"],
                "gantry_mileage": cap["gantry_mileage"], "capture_time_ms": cap["upload_time_ms"],
                "predicted_time_ms": predicted_time,
                "time_error_ms": predicted_time - int(cap["upload_time_ms"]),
                "matched_track_id": complete.loc[nearest, "track_id"],
                "match_status": "matched" if abs(predicted_time - int(cap["upload_time_ms"])) <= 10_000 else "time_mismatch",
            })
        pd.DataFrame(checkpoint_rows).to_csv(
            output.with_name(f"{output.stem}_approved_checkpoint_correspondence.csv"), index=False, encoding="utf-8-sig",
        )
        report["checkpoint_rows"] = checkpoint_rows
    con.close()
    (output.with_name(f"{output.stem}_report.json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print("INITIAL GPS/CAPTURE RANKING")
    print(initial_ranking.head(20).to_string(index=False))
    print("\nSUCCESSOR RANKING")
    print(ranking.head(20).to_string(index=False))
    print("\nMATCH REPORT")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
