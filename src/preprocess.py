"""Load trajectories, build step features, and slice windows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler

FEATURE_DIM = 8
FEATURE_NAMES = [
    "speed",
    "d_speed",
    "dt",
    "wayno",
    "direct",
    "scope_center",
    "scope_width",
    "d_tpoint",
]


def load_trajectories(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Load JSON and group points by true trajectory ``ID`` (not fake plate keys)."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict of trajectories, got {type(data)}")

    required = {"TIME", "Speed", "Wayno", "Tpointno", "Direct", "Scope", "ID"}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for plate_key, points in data.items():
        if not isinstance(points, list) or not points:
            raise ValueError(f"Group {plate_key} is empty or not a list")
        missing = required - set(points[0].keys())
        if missing:
            raise ValueError(f"Group {plate_key} missing fields: {sorted(missing)}")
        for p in points:
            if "ID" not in p:
                raise ValueError(f"Point in group {plate_key} missing ID")
            tid = str(p["ID"])
            grouped.setdefault(tid, []).append(p)

    out: dict[str, list[dict[str, Any]]] = {}
    for tid, pts in grouped.items():
        pts_sorted = sorted(pts, key=lambda p: (float(p["TIME"]), float(p.get("SN", 0))))
        out[tid] = pts_sorted
    return out


def points_to_features(
    points: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (T, 8) features and (T,) speeds."""
    n = len(points)
    times = np.array([float(p["TIME"]) for p in points], dtype=np.float64)
    speeds = np.array([float(p["Speed"]) for p in points], dtype=np.float64)
    waynos = np.array([float(p["Wayno"]) for p in points], dtype=np.float64)
    directs = np.array([float(p["Direct"]) for p in points], dtype=np.float64)
    tpoints = np.array([float(p["Tpointno"]) for p in points], dtype=np.float64)

    scope_center = np.zeros(n, dtype=np.float64)
    scope_width = np.zeros(n, dtype=np.float64)
    for i, p in enumerate(points):
        scope = p["Scope"]
        if isinstance(scope, (list, tuple)) and len(scope) >= 2:
            a, b = float(scope[0]), float(scope[1])
            scope_center[i] = 0.5 * (a + b)
            scope_width[i] = abs(b - a)
        else:
            scope_center[i] = float(scope) if scope is not None else 0.0
            scope_width[i] = 0.0

    dt = np.zeros(n, dtype=np.float64)
    dt[1:] = times[1:] - times[:-1]
    positive = dt[1:][dt[1:] > 0]
    median_dt = float(np.median(positive)) if len(positive) else 1.0
    dt[0] = median_dt
    dt[dt <= 0] = median_dt

    d_speed = np.zeros(n, dtype=np.float64)
    d_speed[1:] = speeds[1:] - speeds[:-1]

    d_tpoint = np.zeros(n, dtype=np.float64)
    d_tpoint[1:] = tpoints[1:] - tpoints[:-1]

    feats = np.stack(
        [
            speeds,
            d_speed,
            dt,
            waynos,
            directs,
            scope_center,
            scope_width,
            d_tpoint,
        ],
        axis=1,
    )
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats.astype(np.float32), speeds.astype(np.float32)


def make_windows(
    feats: np.ndarray,
    window_size: int = 64,
    stride: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice (T, F) into (N, W, F) windows and (N, W) masks (1=valid)."""
    t, f = feats.shape
    if t == 0:
        return (
            np.zeros((0, window_size, f), dtype=np.float32),
            np.zeros((0, window_size), dtype=np.float32),
        )

    if t < window_size:
        pad = window_size - t
        padded = np.concatenate(
            [np.zeros((pad, f), dtype=feats.dtype), feats], axis=0
        )
        mask = np.concatenate(
            [np.zeros(pad, dtype=np.float32), np.ones(t, dtype=np.float32)]
        )
        return padded[None, ...], mask[None, ...]

    xs: list[np.ndarray] = []
    ms: list[np.ndarray] = []
    for start in range(0, t - window_size + 1, stride):
        xs.append(feats[start : start + window_size])
        ms.append(np.ones(window_size, dtype=np.float32))
    # ensure last segment covered
    last_start = t - window_size
    if (t - window_size) % stride != 0:
        xs.append(feats[last_start:])
        ms.append(np.ones(window_size, dtype=np.float32))
    return np.stack(xs, axis=0), np.stack(ms, axis=0)


def fit_scaler(windows_x: np.ndarray, masks: np.ndarray) -> StandardScaler:
    """Fit StandardScaler on valid (non-padded) timesteps."""
    n, w, f = windows_x.shape
    flat = windows_x.reshape(-1, f)
    flat_mask = masks.reshape(-1) > 0.5
    scaler = StandardScaler()
    if flat_mask.sum() == 0:
        scaler.fit(flat)
    else:
        scaler.fit(flat[flat_mask])
    return scaler


def transform_windows(
    windows_x: np.ndarray, scaler: StandardScaler
) -> np.ndarray:
    n, w, f = windows_x.shape
    flat = windows_x.reshape(-1, f)
    out = scaler.transform(flat).astype(np.float32)
    return out.reshape(n, w, f)


def build_dataset(
    data_path: str | Path,
    window_size: int = 64,
    stride: int = 16,
) -> dict[str, Any]:
    trajs = load_trajectories(data_path)
    traj_ids = list(trajs.keys())
    feats_by_id: dict[str, np.ndarray] = {}
    speeds_by_id: dict[str, np.ndarray] = {}
    points_by_id = trajs

    all_x: list[np.ndarray] = []
    all_m: list[np.ndarray] = []
    window_traj_idx: list[int] = []

    for i, tid in enumerate(traj_ids):
        feats, speeds = points_to_features(trajs[tid])
        feats_by_id[tid] = feats
        speeds_by_id[tid] = speeds
        x, m = make_windows(feats, window_size=window_size, stride=stride)
        all_x.append(x)
        all_m.append(m)
        window_traj_idx.extend([i] * len(x))

    windows_x = np.concatenate(all_x, axis=0) if all_x else np.zeros(
        (0, window_size, FEATURE_DIM), dtype=np.float32
    )
    windows_m = np.concatenate(all_m, axis=0) if all_m else np.zeros(
        (0, window_size), dtype=np.float32
    )
    scaler = fit_scaler(windows_x, windows_m)
    windows_x_scaled = transform_windows(windows_x, scaler)

    return {
        "traj_ids": traj_ids,
        "points_by_id": points_by_id,
        "feats_by_id": feats_by_id,
        "speeds_by_id": speeds_by_id,
        "windows_x": windows_x_scaled,
        "windows_m": windows_m,
        "window_traj_idx": np.array(window_traj_idx, dtype=np.int64),
        "scaler": scaler,
    }
