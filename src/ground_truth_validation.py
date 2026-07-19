"""真实车辆真值、GPS、插值和卡口车牌的一体化验证工具。"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RealVehicleTruth:
    """一辆真实车辆的人工确认真值；ID 顺序即真实行驶顺序。"""

    ordered_track_ids: tuple[str, ...]
    plate_number: str = ""
    direction: int | None = None
    source: str = "human_visual"

    @property
    def true_edges(self) -> list[tuple[str, str]]:
        return list(zip(self.ordered_track_ids, self.ordered_track_ids[1:]))


def load_real_vehicle_truth(path: str | Path) -> RealVehicleTruth:
    """读取 JSON/CSV 真值，拒绝无顺序的集合，避免悄悄猜测轨迹先后。"""
    source_path = Path(path)
    if source_path.suffix.lower() == ".json":
        payload = json.loads(source_path.read_text(encoding="utf-8-sig"))
        ids = payload.get("ordered_track_ids") or payload.get("track_ids")
        if not isinstance(ids, list) or not ids:
            raise ValueError("真值 JSON 必须包含非空 ordered_track_ids 数组")
        return RealVehicleTruth(
            tuple(str(item) for item in ids), str(payload.get("plate_number", "")),
            int(payload["direction"]) if payload.get("direction") is not None else None,
            str(payload.get("source", "human_visual")),
        )
    if source_path.suffix.lower() == ".csv":
        frame = pd.read_csv(source_path, dtype=str, encoding="utf-8-sig")
        if "track_id" not in frame.columns:
            raise ValueError("真值 CSV 必须包含 track_id 列")
        if "order" in frame.columns:
            frame = frame.assign(_order=pd.to_numeric(frame["order"], errors="raise")).sort_values("_order")
        plate = str(frame["plate_number"].dropna().iloc[0]) if "plate_number" in frame and frame["plate_number"].notna().any() else ""
        direction = int(frame["direction"].dropna().iloc[0]) if "direction" in frame and frame["direction"].notna().any() else None
        return RealVehicleTruth(tuple(frame["track_id"].astype(str)), plate, direction)
    raise ValueError("真值仅支持 .json 或 .csv")


def _milepost_to_meters(value: Any) -> float | None:
    match = re.fullmatch(r"K\s*(\d+)\s*\+\s*(\d+(?:\.\d+)?)", str(value or "").strip(), re.I)
    return float(match.group(1)) * 1000.0 + float(match.group(2)) if match else None


def load_gps_reference(path: str | Path, plate_number: str = "") -> pd.DataFrame:
    """读取平面 CSV 或 JSONL GPS/E1 数据，统一为 TIME/GPS_MILEAGE/lon/lat。"""
    source_path = Path(path)
    records: list[dict[str, Any]] = []
    if source_path.suffix.lower() == ".csv":
        raw_rows: Iterable[dict[str, Any]] = csv.DictReader(source_path.open("r", encoding="utf-8-sig", newline=""))
    else:
        def json_rows():
            with source_path.open("r", encoding="utf-8-sig") as handle:
                for line in handle:
                    if line.strip():
                        yield json.loads(line)
        raw_rows = json_rows()
    for row in raw_rows:
        nested = row.get("targetList") if isinstance(row, dict) else None
        items = nested if isinstance(nested, list) else [row]
        for item in items:
            plate = str(item.get("plateNum") or item.get("picLicense") or item.get("plate_number") or "")
            # 单车GPS文件常没有车牌列；仅在文件明确给出不同车牌时排除。
            if plate_number and plate and plate != plate_number:
                continue
            time_ms = (
                item.get("gpsTime") or item.get("timestamp_ms")
                or item.get("time_ms") or row.get("ingestTime")
            )
            if time_ms is None:
                continue
            mileage = item.get("mileage") or item.get("Tpointno")
            if mileage is None:
                mileage = _milepost_to_meters(item.get("stakeNum"))
            records.append({
                "TIME": int(float(time_ms)),
                "GPS_MILEAGE": float(mileage) if mileage is not None else np.nan,
                "longitude": pd.to_numeric(item.get("longitude", item.get("lon")), errors="coerce"),
                "latitude": pd.to_numeric(item.get("latitude", item.get("lat")), errors="coerce"),
                "GPS_SPEED": pd.to_numeric(item.get("runningSpeed", item.get("speed")), errors="coerce"),
                "plate_number": plate,
                "point_source": "gps_reference",
            })
    if not records:
        return pd.DataFrame(columns=["TIME", "GPS_MILEAGE", "longitude", "latitude", "GPS_SPEED", "plate_number", "point_source"])
    return pd.DataFrame(records).sort_values("TIME").drop_duplicates(["TIME", "plate_number"]).reset_index(drop=True)


def interpolate_chain(
    chain: Iterable[str], trajectories: Mapping[str, pd.DataFrame], *,
    step_ms: int = 200, max_speed_kmh: float = 240.0, max_overlap_ms: int = 500,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """只在已接受链的正时间缺口内线性插值，并显式保留点来源。"""
    ids = list(chain)
    pieces: list[pd.DataFrame] = []
    issues: list[dict[str, Any]] = []
    for index, track_id in enumerate(ids):
        observed = trajectories[track_id].copy().sort_values("TIME")
        observed["track_id"] = str(track_id)
        observed["point_source"] = "observed_raster"
        pieces.append(observed)
        if index == len(ids) - 1:
            continue
        next_id = ids[index + 1]
        following = trajectories[next_id].sort_values("TIME")
        t0, t1 = int(observed["TIME"].iloc[-1]), int(following["TIME"].iloc[0])
        p0, p1 = float(observed["Tpointno"].iloc[-1]), float(following["Tpointno"].iloc[0])
        gap_ms = t1 - t0
        speed_kmh = abs(p1 - p0) / max(gap_ms / 1000.0, 0.05) * 3.6
        source_displacement = float(observed["Tpointno"].iloc[-1] - observed["Tpointno"].iloc[0])
        gap_displacement = p1 - p0
        direction_conflict = (
            abs(source_displacement) >= 1.0 and abs(gap_displacement) >= 1.0
            and np.sign(source_displacement) != np.sign(gap_displacement)
        )
        tolerated_overlap = -max_overlap_ms <= gap_ms <= 0
        if ((gap_ms < -max_overlap_ms)
                or (not tolerated_overlap and speed_kmh > max_speed_kmh)
                or direction_conflict):
            reason = "excessive_overlap" if gap_ms < -max_overlap_ms else (
                "physical_speed_limit" if speed_kmh > max_speed_kmh else "direction_conflict"
            )
            issues.append({
                "from": str(track_id), "to": str(next_id), "gap_ms": gap_ms,
                "implied_speed_kmh": speed_kmh,
                "reason": reason,
            })
            continue
        if tolerated_overlap:
            # 两个检测器在切换边界短暂同时报点，合并阶段按时间去重即可，无需伪造插值。
            continue
        times = np.arange(t0 + step_ms, t1, step_ms, dtype=np.int64)
        if not len(times):
            continue
        ratio = (times - t0) / gap_ms
        lane0, lane1 = int(observed["Wayno"].iloc[-1]), int(following["Wayno"].iloc[0])
        direct = int(observed["Direct"].iloc[-1]) if "Direct" in observed else 0
        interpolated = pd.DataFrame({
            "TIME": times,
            "Tpointno": p0 + ratio * (p1 - p0),
            "Speed": np.full(len(times), speed_kmh / 3.6),
            "Wayno": np.rint(lane0 + ratio * (lane1 - lane0)).astype(int),
            "Direct": np.full(len(times), direct),
            "track_id": [f"{track_id}->{next_id}"] * len(times),
            "point_source": ["interpolated"] * len(times),
        })
        pieces.append(interpolated)
    if not pieces:
        return pd.DataFrame(), issues
    complete = pd.concat(pieces, ignore_index=True).sort_values("TIME").drop_duplicates("TIME", keep="first")
    return complete.reset_index(drop=True), issues


def validate_gps_alignment(complete: pd.DataFrame, gps: pd.DataFrame) -> dict[str, Any]:
    """按时间插值比较GPS里程；无道路里程时明确返回不可计算。"""
    usable = gps.dropna(subset=["GPS_MILEAGE"]) if not gps.empty else gps
    if complete.empty or usable.empty:
        return {"matched_points": 0, "mae_m": None, "rmse_m": None, "status": "missing_mileage_reference"}
    t = complete["TIME"].to_numpy(dtype=float)
    p = complete["Tpointno"].to_numpy(dtype=float)
    mask = (usable["TIME"] >= t.min()) & (usable["TIME"] <= t.max())
    usable = usable[mask]
    if usable.empty:
        return {"matched_points": 0, "mae_m": None, "rmse_m": None, "status": "no_time_overlap"}
    predicted = np.interp(usable["TIME"].to_numpy(dtype=float), t, p)
    error = predicted - usable["GPS_MILEAGE"].to_numpy(dtype=float)
    return {
        "matched_points": int(len(error)), "mae_m": float(np.mean(np.abs(error))),
        "rmse_m": float(np.sqrt(np.mean(np.square(error)))), "max_abs_error_m": float(np.max(np.abs(error))),
        "status": "ok",
    }


def validate_checkpoint_correspondence(
    complete: pd.DataFrame, trajectories: Mapping[str, pd.DataFrame], chain: Iterable[str],
    *, expected_plate: str = "", time_tolerance_ms: int = 10_000,
) -> pd.DataFrame:
    """将链内卡口事件与完整轨迹对齐，并区分冲突、未知和自动证据。"""
    rows: list[dict[str, Any]] = []
    if complete.empty:
        return pd.DataFrame(rows)
    times = complete["TIME"].to_numpy(dtype=float)
    positions = complete["Tpointno"].to_numpy(dtype=float)
    for track_id in chain:
        for event in trajectories[track_id].attrs.get("checkpoint_events", []):
            mileage = float(event["mileage"])
            nearest = int(np.argmin(np.abs(positions - mileage)))
            predicted_time = int(times[nearest])
            captured_time = int(event["time_ms"])
            plate = str(event.get("plate", ""))
            level = str(event.get("validation_level", event.get("source", "unknown")))
            if not plate:
                status = "unknown"
            elif expected_plate and plate != expected_plate and level in {"manual", "human_confirmed", "confirmed"}:
                status = "plate_conflict"
            elif abs(predicted_time - captured_time) > time_tolerance_ms:
                status = "time_mismatch"
            else:
                status = "matched" if level in {"manual", "human_confirmed", "confirmed"} else "automatic_evidence"
            rows.append({
                "track_id": str(track_id), "checkpoint_id": event.get("label", ""),
                "checkpoint_mileage": mileage, "predicted_time_ms": predicted_time,
                "capture_time_ms": captured_time, "time_error_ms": predicted_time - captured_time,
                "plate_number": plate, "expected_plate": expected_plate,
                "match_status": status, "evidence_level": level,
            })
    return pd.DataFrame(rows)


def evaluate_real_vehicle(
    paths: list[list[str]], truth: RealVehicleTruth, diagnostics: Mapping[str, Any],
) -> dict[str, Any]:
    """报告完整链召回、纯度、顺序和每条真值边的候选排名。"""
    truth_ids = list(truth.ordered_track_ids)
    truth_set = set(truth_ids)
    best_path = max(paths, key=lambda path: len(set(path) & truth_set), default=[])
    recovered = [item for item in best_path if item in truth_set]
    missing = [item for item in truth_ids if item not in best_path]
    foreign = [item for item in best_path if item not in truth_set]
    order_correct = recovered == [item for item in truth_ids if item in recovered]
    edge_lookup = {
        (str(row["source"]), str(row["target"])): row
        for row in diagnostics.get("edge_rows", [])
    }
    edge_report = []
    for source, target in truth.true_edges:
        row = edge_lookup.get((source, target))
        edge_report.append({
            "source": source, "target": target,
            "entered_similarity_stage": row is not None,
            "similarity": row.get("similarity") if row else None,
            "source_rank": row.get("source_rank") if row else None,
            "accepted": bool(row and row.get("accepted")),
            "reject_reason": row.get("reject_reason", "not_in_candidate_window") if row else "not_in_candidate_window",
        })
    return {
        "truth_track_count": len(truth_ids), "best_path": best_path,
        "track_recall": len(recovered) / len(truth_ids) if truth_ids else 0.0,
        "chain_purity": len(recovered) / len(best_path) if best_path else 0.0,
        "order_correct": order_correct, "exact_chain_match": best_path == truth_ids,
        "missing_track_ids": missing, "foreign_track_ids": foreign,
        "true_edge_candidate_recall": sum(row["entered_similarity_stage"] for row in edge_report) / len(edge_report) if edge_report else 1.0,
        "true_edge_top1_rate": sum(row["source_rank"] == 1 for row in edge_report) / len(edge_report) if edge_report else 1.0,
        "edge_report": edge_report,
    }
