"""Find same-driver candidates across different trajectory IDs.

Carnumber is ignored. Only traj ID defines a track.
Signals used:
1) Spatiotemporal continuation: track A ends near where B starts (short time gap + close Scope/Tpoint/Wayno)
2) Driving-style similarity: online baseline feature cosine similarity
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Tr_fiber.jsonl"
OUT_DIR = ROOT / "artifacts" / "same_driver"
MIN_POINTS = 50
SIM_THRESHOLD = 0.94
TOP_K = 150
# continuation heuristics
MAX_GAP_S = 180.0
MAX_SCOPE_DIST = 80.0
MAX_TPOINT_DIST = 80.0


def log(msg: str) -> None:
    print(msg, flush=True)


def scope_center(scope) -> float:
    if isinstance(scope, (list, tuple)) and len(scope) >= 2:
        return 0.5 * (float(scope[0]) + float(scope[1]))
    try:
        return float(scope)
    except Exception:
        return 0.0


class TrackAgg:
    __slots__ = (
        "n",
        "t0",
        "t1",
        "sum_speed",
        "sum_speed2",
        "min_speed",
        "max_speed",
        "sum_abs_ds",
        "n_accel",
        "n_decel",
        "prev_speed",
        "waynos",
        "way_switches",
        "prev_way",
        "directs",
        "tpoints",
        "sum_scope_w",
        # endpoints for continuity
        "first_t",
        "first_scope",
        "first_tpoint",
        "first_way",
        "first_direct",
        "first_speed",
        "last_t",
        "last_scope",
        "last_tpoint",
        "last_way",
        "last_direct",
        "last_speed",
    )

    def __init__(self) -> None:
        self.n = 0
        self.t0 = None
        self.t1 = None
        self.sum_speed = 0.0
        self.sum_speed2 = 0.0
        self.min_speed = 1e18
        self.max_speed = -1e18
        self.sum_abs_ds = 0.0
        self.n_accel = 0
        self.n_decel = 0
        self.prev_speed = None
        self.waynos = set()
        self.way_switches = 0
        self.prev_way = None
        self.directs: dict[int, int] = defaultdict(int)
        self.tpoints = set()
        self.sum_scope_w = 0.0
        self.first_t = None
        self.first_scope = None
        self.first_tpoint = None
        self.first_way = None
        self.first_direct = None
        self.first_speed = None
        self.last_t = None
        self.last_scope = None
        self.last_tpoint = None
        self.last_way = None
        self.last_direct = None
        self.last_speed = None

    def update(self, p: dict, frame_time) -> None:
        t = float(p.get("TIME", frame_time or 0))
        sp = float(p.get("Speed") or 0.0)
        way = float(p.get("Wayno") or 0.0)
        tp = float(p.get("Tpointno") or 0.0)
        d = int(float(p.get("Direct") or 0))
        sc = scope_center(p.get("Scope"))
        scope = p.get("Scope") or [0, 0]
        if isinstance(scope, (list, tuple)) and len(scope) >= 2:
            w = abs(float(scope[1]) - float(scope[0]))
        else:
            w = 0.0

        if self.t0 is None or t < self.t0:
            self.t0 = t
        if self.t1 is None or t > self.t1:
            self.t1 = t

        # endpoints by time
        if self.first_t is None or t < self.first_t:
            self.first_t = t
            self.first_scope = sc
            self.first_tpoint = tp
            self.first_way = way
            self.first_direct = d
            self.first_speed = sp
        if self.last_t is None or t >= self.last_t:
            self.last_t = t
            self.last_scope = sc
            self.last_tpoint = tp
            self.last_way = way
            self.last_direct = d
            self.last_speed = sp

        self.n += 1
        self.sum_speed += sp
        self.sum_speed2 += sp * sp
        self.min_speed = min(self.min_speed, sp)
        self.max_speed = max(self.max_speed, sp)
        self.sum_scope_w += w
        self.waynos.add(way)
        self.tpoints.add(tp)
        self.directs[d] += 1
        if self.prev_speed is not None:
            ds = sp - self.prev_speed
            self.sum_abs_ds += abs(ds)
            if ds > 0:
                self.n_accel += 1
            elif ds < 0:
                self.n_decel += 1
        self.prev_speed = sp
        if self.prev_way is not None and way != self.prev_way:
            self.way_switches += 1
        self.prev_way = way

    def vector(self) -> np.ndarray:
        n = max(self.n, 1)
        mean = self.sum_speed / n
        var = max(self.sum_speed2 / n - mean * mean, 0.0)
        std = math.sqrt(var)
        dur = (self.t1 - self.t0) if self.t0 is not None and self.t1 is not None else 0.0
        n_trans = max(self.n - 1, 1)
        main_d = max(self.directs.items(), key=lambda kv: kv[1])[0] if self.directs else 0
        main_ratio = self.directs.get(main_d, 0) / n
        return np.array(
            [
                mean,
                std,
                self.min_speed if self.min_speed < 1e17 else 0.0,
                self.max_speed if self.max_speed > -1e17 else 0.0,
                self.sum_abs_ds / n_trans,
                self.n_accel / n_trans,
                self.n_decel / n_trans,
                dur,
                float(self.n),
                float(len(self.waynos)),
                float(self.way_switches),
                float(len(self.tpoints)),
                main_ratio,
                self.sum_scope_w / n,
            ],
            dtype=np.float32,
        )


def scan(path: Path, max_lines: int | None) -> dict[str, TrackAgg]:
    aggs: dict[str, TrackAgg] = {}
    n_lines = 0
    n_points = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            n_lines += 1
            if max_lines and n_lines > max_lines:
                break
            if n_lines % 100000 == 0:
                log(f"  lines={n_lines:,} ids={len(aggs):,} points={n_points:,}")
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            ft = obj.get("TIME")
            for p in obj.get("TDATA") or []:
                tid = p.get("ID")
                if tid is None:
                    continue
                tid = str(tid)
                if tid not in aggs:
                    aggs[tid] = TrackAgg()
                aggs[tid].update(p, ft)
                n_points += 1
    log(f"scan done lines={n_lines:,} ids={len(aggs):,} points={n_points:,}")
    return aggs


def continuation_score(a: TrackAgg, b: TrackAgg) -> tuple[float, dict]:
    """Score whether B continues A in space-time (A ends then B starts)."""
    gap_s = (b.first_t - a.last_t) / 1000.0
    if gap_s < -5 or gap_s > MAX_GAP_S:
        return -1.0, {}
    scope_dist = abs((b.first_scope or 0) - (a.last_scope or 0))
    tpoint_dist = abs((b.first_tpoint or 0) - (a.last_tpoint or 0))
    way_ok = (a.last_way == b.first_way) or (a.last_way is None)
    dir_ok = (a.last_direct == b.first_direct) or (a.last_direct is None)
    speed_diff = abs((b.first_speed or 0) - (a.last_speed or 0))

    if scope_dist > MAX_SCOPE_DIST and tpoint_dist > MAX_TPOINT_DIST:
        return -1.0, {}

    # higher is better
    score = 0.0
    score += max(0.0, 1.0 - gap_s / MAX_GAP_S) * 1.2
    score += max(0.0, 1.0 - scope_dist / MAX_SCOPE_DIST) * 1.0
    score += max(0.0, 1.0 - tpoint_dist / MAX_TPOINT_DIST) * 1.0
    if way_ok:
        score += 0.4
    if dir_ok:
        score += 0.4
    score += max(0.0, 1.0 - min(speed_diff, 20.0) / 20.0) * 0.5

    detail = {
        "gap_s": gap_s,
        "scope_dist": scope_dist,
        "tpoint_dist": tpoint_dist,
        "same_way": bool(way_ok),
        "same_direct": bool(dir_ok),
        "speed_diff": speed_diff,
        "end_scope_a": a.last_scope,
        "start_scope_b": b.first_scope,
        "end_tpoint_a": a.last_tpoint,
        "start_tpoint_b": b.first_tpoint,
    }
    return score, detail


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--data", type=str, default=str(DATA))
    args = ap.parse_args()
    data = Path(args.data)
    if not data.exists():
        raise SystemExit(f"not found: {data}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"reading {data} ({data.stat().st_size/1e9:.2f} GB)")
    log("NOTE: Carnumber ignored; only trajectory ID is used.")
    aggs = scan(data, args.max_lines)

    ids = [t for t, a in aggs.items() if a.n >= MIN_POINTS]
    log(f"ids >= {MIN_POINTS} pts: {len(ids)}")

    meta = {}
    for tid in ids:
        a = aggs[tid]
        meta[tid] = {
            "traj_id": tid,
            "n_points": a.n,
            "t_start": a.first_t,
            "t_end": a.last_t,
            "mean_speed": a.sum_speed / max(a.n, 1),
            "vec": a.vector(),
            "agg": a,
        }

    # --- Signal 1: spatiotemporal continuation ---
    # Sort by end time; for each track, search tracks that start soon after.
    by_end = sorted(ids, key=lambda t: meta[t]["t_end"])
    by_start = sorted(ids, key=lambda t: meta[t]["t_start"])
    start_times = np.array([meta[t]["t_start"] for t in by_start], dtype=np.float64)

    cont_rows = []
    for tid_a in by_end:
        a = meta[tid_a]["agg"]
        t_end = a.last_t
        # binary search window for B starts in (t_end-5s, t_end+MAX_GAP]
        lo = np.searchsorted(start_times, t_end - 5000.0, side="left")
        hi = np.searchsorted(start_times, t_end + MAX_GAP_S * 1000.0, side="right")
        for j in range(lo, hi):
            tid_b = by_start[j]
            if tid_b == tid_a:
                continue
            score, detail = continuation_score(a, meta[tid_b]["agg"])
            if score < 1.2:  # filter weak links
                continue
            cont_rows.append(
                {
                    "traj_id_a": tid_a,
                    "traj_id_b": tid_b,
                    "cont_score": score,
                    "n_a": meta[tid_a]["n_points"],
                    "n_b": meta[tid_b]["n_points"],
                    **detail,
                    "reason": "spatiotemporal_continuation",
                }
            )
    df_cont = pd.DataFrame(cont_rows)
    if len(df_cont):
        df_cont = df_cont.sort_values("cont_score", ascending=False)
    p1 = OUT_DIR / "spatiotemporal_links.csv"
    df_cont.to_csv(p1, index=False, encoding="utf-8-sig")
    log(f"wrote {p1} rows={len(df_cont)}")

    # --- Signal 2: feature similarity on longest tracks ---
    ids_sorted = sorted(ids, key=lambda t: -meta[t]["n_points"])[:4000]
    log(f"feature similarity on top-{len(ids_sorted)} longest tracks")
    X = np.stack([meta[t]["vec"] for t in ids_sorted])
    Xz = StandardScaler().fit_transform(X)
    S = cosine_similarity(Xz)

    # index map for quick lookup of sim on continuation pairs
    idx = {t: i for i, t in enumerate(ids_sorted)}

    sim_rows = []
    n = len(ids_sorted)
    for i in range(n):
        for j in range(i + 1, n):
            s = float(S[i, j])
            if s < SIM_THRESHOLD:
                continue
            a, b = ids_sorted[i], ids_sorted[j]
            if meta[a]["t_start"] > meta[b]["t_start"]:
                a, b = b, a
            gap_s = (meta[b]["t_start"] - meta[a]["t_end"]) / 1000.0
            sim_rows.append(
                {
                    "traj_id_a": a,
                    "traj_id_b": b,
                    "cosine_sim": s,
                    "gap_s": gap_s,
                    "n_a": meta[a]["n_points"],
                    "n_b": meta[b]["n_points"],
                    "reason": "feature_sim",
                }
            )
    df_sim = pd.DataFrame(sim_rows)
    if len(df_sim):
        # prefer pairs that are temporally near (possible same trip fragments)
        df_sim["rank_score"] = df_sim["cosine_sim"] + df_sim["gap_s"].apply(
            lambda g: 0.35 if 0 <= g <= 180 else (0.1 if 0 <= g <= 600 else 0.0)
        )
        df_sim = df_sim.sort_values("rank_score", ascending=False)
    p2 = OUT_DIR / "feature_similar_pairs.csv"
    df_sim.to_csv(p2, index=False, encoding="utf-8-sig")
    log(f"wrote {p2} rows={len(df_sim)}")

    # --- Merge candidates (NO carnumber) ---
    cands = []
    for _, r in df_cont.head(TOP_K * 2).iterrows() if len(df_cont) else []:
        extra = 0.0
        ia, ib = idx.get(r["traj_id_a"]), idx.get(r["traj_id_b"])
        sim = np.nan
        if ia is not None and ib is not None:
            sim = float(S[ia, ib])
            extra += 0.5 * sim
        cands.append(
            {
                "traj_id_a": r["traj_id_a"],
                "traj_id_b": r["traj_id_b"],
                "gap_s": r["gap_s"],
                "scope_dist": r["scope_dist"],
                "tpoint_dist": r["tpoint_dist"],
                "same_way": r["same_way"],
                "same_direct": r["same_direct"],
                "cosine_sim": sim,
                "reason": "spatiotemporal_continuation",
                "score": float(r["cont_score"]) + extra,
            }
        )

    for _, r in (df_sim.head(TOP_K).iterrows() if len(df_sim) else []):
        # skip if already strong continuation
        cands.append(
            {
                "traj_id_a": r["traj_id_a"],
                "traj_id_b": r["traj_id_b"],
                "gap_s": r["gap_s"],
                "scope_dist": np.nan,
                "tpoint_dist": np.nan,
                "same_way": np.nan,
                "same_direct": np.nan,
                "cosine_sim": r["cosine_sim"],
                "reason": "feature_sim",
                "score": float(r["rank_score"]),
            }
        )

    df_c = pd.DataFrame(cands)
    if len(df_c):
        df_c["_k"] = df_c.apply(
            lambda r: "|".join(sorted([str(r.traj_id_a), str(r.traj_id_b)])), axis=1
        )
        df_c = (
            df_c.sort_values("score", ascending=False)
            .drop_duplicates("_k")
            .drop(columns="_k")
        )
    p3 = OUT_DIR / "same_driver_candidates.csv"
    df_c.to_csv(p3, index=False, encoding="utf-8-sig")
    log(f"wrote {p3} rows={len(df_c)}")

    # remove outdated carnumber-based outputs if present
    for stale in (
        "same_carnumber_multi_id.csv",
        "carnumber_id_groups.csv",
    ):
        sp = OUT_DIR / stale
        if sp.exists():
            sp.unlink()
            log(f"removed obsolete {sp.name}")

    log("\n=== TOP candidates (ID-only; spatiotemporal + features) ===")
    if len(df_c):
        cols = [
            "traj_id_a",
            "traj_id_b",
            "gap_s",
            "scope_dist",
            "tpoint_dist",
            "same_way",
            "same_direct",
            "cosine_sim",
            "reason",
            "score",
        ]
        log(df_c[cols].head(30).to_string(index=False))
    else:
        log("(none)")


if __name__ == "__main__":
    main()
