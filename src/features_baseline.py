"""Whole-trajectory statistical baseline features."""

from __future__ import annotations

from typing import Any

import numpy as np

def _mode(arr: np.ndarray) -> float:
    vals, counts = np.unique(arr, return_counts=True)
    return float(vals[np.argmax(counts)])


BASELINE_NAMES = [
    "speed_mean",
    "speed_std",
    "speed_min",
    "speed_max",
    "speed_p25",
    "speed_p50",
    "speed_p75",
    "abs_dspeed_mean",
    "accel_ratio",
    "decel_ratio",
    "low_speed_ratio",
    "duration",
    "mean_dt",
    "n_points",
    "n_unique_wayno",
    "wayno_switches",
    "n_unique_tpoint",
    "main_direct_ratio",
    "scope_width_mean",
    "scope_center_std",
]


def compute_baseline_vector(
    points: list[dict[str, Any]],
    feats: np.ndarray,
    speeds: np.ndarray,
) -> np.ndarray:
    """Compute a fixed-length statistical vector for one trajectory."""
    speeds = np.asarray(speeds, dtype=np.float64)
    n = len(speeds)
    if n == 0:
        return np.zeros(len(BASELINE_NAMES), dtype=np.float32)

    dspeed = np.diff(speeds) if n > 1 else np.array([0.0])
    times = np.array([float(p["TIME"]) for p in points], dtype=np.float64)
    dt = np.diff(times) if n > 1 else np.array([1.0])
    dt = np.where(dt > 0, dt, np.nan)
    mean_dt = float(np.nanmean(dt)) if np.any(~np.isnan(dt)) else 1.0
    duration = float(times[-1] - times[0]) if n > 1 else 0.0

    waynos = np.array([float(p["Wayno"]) for p in points])
    tpoints = np.array([float(p["Tpointno"]) for p in points])
    directs = np.array([float(p["Direct"]) for p in points])

    widths = []
    centers = []
    for p in points:
        scope = p["Scope"]
        if isinstance(scope, (list, tuple)) and len(scope) >= 2:
            a, b = float(scope[0]), float(scope[1])
            widths.append(abs(b - a))
            centers.append(0.5 * (a + b))
        else:
            widths.append(0.0)
            centers.append(0.0)
    widths = np.asarray(widths, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)

    low_thr = max(float(np.percentile(speeds, 25)), 1e-6)
    vals = [
        float(np.mean(speeds)),
        float(np.std(speeds)),
        float(np.min(speeds)),
        float(np.max(speeds)),
        float(np.percentile(speeds, 25)),
        float(np.percentile(speeds, 50)),
        float(np.percentile(speeds, 75)),
        float(np.mean(np.abs(dspeed))),
        float(np.mean(dspeed > 0)),
        float(np.mean(dspeed < 0)),
        float(np.mean(speeds <= low_thr)),
        duration,
        mean_dt,
        float(n),
        float(len(np.unique(waynos))),
        float(np.sum(waynos[1:] != waynos[:-1])) if n > 1 else 0.0,
        float(len(np.unique(tpoints))),
        float(np.mean(directs == _mode(directs))) if n else 0.0,
        float(np.mean(widths)),
        float(np.std(centers)),
    ]
    vec = np.asarray(vals, dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
