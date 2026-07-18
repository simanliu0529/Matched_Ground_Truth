"""Stitch fragmented trajectory IDs back into full vehicle trajectories.

Idea: sensor mis-detection breaks one vehicle's pass into several ID fragments.
Re-link them using spatio-temporal continuity along the fiber coordinate
``Tpointno``: a successor fragment must start, shortly after a predecessor
ends, at the position predicted by the predecessor's velocity, in the same
direction / compatible lane and at a similar speed.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SLICE = ROOT / "artifacts" / "fragments_slice.pkl"
OUT_CSV = ROOT / "artifacts" / "stitch_groups.csv"


def _majority(a: np.ndarray) -> int:
    vals, counts = np.unique(a, return_counts=True)
    return int(vals[int(np.argmax(counts))])


def summarize(fragments: dict) -> pd.DataFrame:
    rows = []
    for pid, fr in fragments.items():
        t = fr["t"].astype(np.float64)
        p = fr["p"].astype(np.float64)
        v = fr["v"].astype(np.float64)
        n = len(t)
        dur_s = (t[-1] - t[0]) / 1000.0 if n > 1 else 0.0
        disp = p[-1] - p[0]
        vel = disp / dur_s if dur_s > 0 else 0.0  # tpoint units / s (signed)
        direction = int(np.sign(disp)) if disp != 0 else _majority(fr["d"])
        rows.append(
            {
                "id": pid,
                "n": n,
                "t_start": float(t[0]),
                "t_end": float(t[-1]),
                "p_start": float(p[0]),
                "p_end": float(p[-1]),
                "vel": vel,
                "dir": direction,
                "speed_mean": float(v.mean()),
                "speed_end": float(v[-3:].mean()),
                "speed_start": float(v[:3].mean()),
                "wayno": _majority(fr["w"]),
                "dur_s": dur_s,
            }
        )
    return pd.DataFrame(rows)


def print_diagnostics(df: pd.DataFrame) -> None:
    print("=== fragment diagnostics ===")
    print(f"  fragments: {len(df)}")
    print(f"  singletons (n==1): {(df['n'] == 1).sum()}")
    print(f"  short (n<=5): {(df['n'] <= 5).sum()}")
    moving = df[df["dur_s"] > 0]
    print(f"  direction counts: {df['dir'].value_counts().to_dict()}")
    print(f"  wayno counts: {df['wayno'].value_counts().to_dict()}")
    if len(moving):
        av = moving["vel"].abs()
        print(
            f"  |vel| (tpoint/s): p10={av.quantile(.1):.1f} median={av.median():.1f} "
            f"p90={av.quantile(.9):.1f} max={av.max():.1f}"
        )
        print(
            f"  speed_mean: min={df['speed_mean'].min():.1f} "
            f"median={df['speed_mean'].median():.1f} max={df['speed_mean'].max():.1f}"
        )
        # ratio vel/speed to understand units
        r = (moving["vel"].abs() / moving["speed_mean"].clip(lower=1e-3))
        print(f"  |vel|/speed ratio: median={r.median():.2f} (≈ tpoint-units per speed-unit)")


def link_fragments(
    df: pd.DataFrame,
    gap_max_s: float = 6.0,
    gap_min_s: float = -2.0,
    lane_tol: int = 1,
    speed_tol: float = 12.0,
    pos_rel_tol: float = 0.6,
    pos_abs_min: float = 40.0,
) -> tuple[list[tuple], dict]:
    """Return best one-to-one successor links and union-find group map."""
    df = df.sort_values("t_start").reset_index(drop=True)
    n = len(df)
    t_start = df["t_start"].to_numpy()
    t_end = df["t_end"].to_numpy()
    p_start = df["p_start"].to_numpy()
    p_end = df["p_end"].to_numpy()
    vel = df["vel"].to_numpy()
    direction = df["dir"].to_numpy()
    wayno = df["wayno"].to_numpy()
    speed_end = df["speed_end"].to_numpy()
    speed_start = df["speed_start"].to_numpy()
    ids = df["id"].tolist()

    # index fragments by start time for windowed search
    order_by_start = np.argsort(t_start)
    ts_sorted = t_start[order_by_start]

    candidates = []  # (score, a_idx, b_idx)
    for a in range(n):
        if direction[a] == 0:
            continue
        gap_lo = t_end[a] + gap_min_s * 1000.0
        gap_hi = t_end[a] + gap_max_s * 1000.0
        lo = np.searchsorted(ts_sorted, gap_lo, side="left")
        hi = np.searchsorted(ts_sorted, gap_hi, side="right")
        for k in range(lo, hi):
            b = int(order_by_start[k])
            if b == a:
                continue
            if direction[b] != direction[a]:
                continue
            if abs(int(wayno[a]) - int(wayno[b])) > lane_tol:
                continue
            gap_s = (t_start[b] - t_end[a]) / 1000.0
            # predicted position of A continued to B's start time
            pos_pred = p_end[a] + vel[a] * gap_s
            residual = abs(p_start[b] - pos_pred)
            pos_tol = max(pos_abs_min, pos_rel_tol * abs(vel[a]) * (abs(gap_s) + 1.0))
            if residual > pos_tol:
                continue
            dspeed = abs(speed_end[a] - speed_start[b])
            if dspeed > speed_tol:
                continue
            score = (
                residual / pos_tol
                + dspeed / speed_tol
                + abs(gap_s) / gap_max_s * 0.5
            )
            candidates.append((score, a, b))

    candidates.sort(key=lambda x: x[0])
    used_pred = set()
    used_succ = set()
    links = []
    for score, a, b in candidates:
        if a in used_pred or b in used_succ:
            continue
        used_pred.add(a)
        used_succ.add(b)
        links.append((ids[a], ids[b], float(score)))

    # union-find to form chains
    parent = {pid: pid for pid in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for a_id, b_id, _ in links:
        union(a_id, b_id)

    groups: dict[str, list[str]] = {}
    for pid in ids:
        groups.setdefault(find(pid), []).append(pid)

    return links, groups


def main() -> None:
    ap = argparse.ArgumentParser(description="Stitch fragmented trajectory IDs")
    ap.add_argument("--slice", default=str(DEFAULT_SLICE))
    ap.add_argument("--gap-max-s", type=float, default=6.0)
    ap.add_argument("--speed-tol", type=float, default=12.0)
    ap.add_argument("--pos-rel-tol", type=float, default=0.6)
    args = ap.parse_args()

    with open(args.slice, "rb") as f:
        data = pickle.load(f)
    fragments = data["fragments"]
    meta = data["meta"]
    print("slice meta:", meta)

    df = summarize(fragments)
    print_diagnostics(df)

    links, groups = link_fragments(
        df,
        gap_max_s=args.gap_max_s,
        speed_tol=args.speed_tol,
        pos_rel_tol=args.pos_rel_tol,
    )

    multi = {k: v for k, v in groups.items() if len(v) > 1}
    print("\n=== stitching result ===")
    print(f"  total fragments: {len(df)}")
    print(f"  links formed: {len(links)}")
    print(f"  stitched groups (>=2 fragments): {len(multi)}")
    sizes = sorted((len(v) for v in multi.values()), reverse=True)
    print(f"  group sizes (top 15): {sizes[:15]}")
    frags_in_multi = sum(sizes)
    print(f"  fragments merged into multi-groups: {frags_in_multi}")

    # export groups
    id_to_group = {}
    for gi, (root, members) in enumerate(
        sorted(multi.items(), key=lambda kv: -len(kv[1]))
    ):
        for m in members:
            id_to_group[m] = gi
    df["group"] = df["id"].map(lambda x: id_to_group.get(x, -1))
    df_sorted = df.sort_values(["group", "t_start"], ascending=[True, True])
    df_sorted.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"  saved group table -> {OUT_CSV}")

    # show a few example stitched groups
    print("\n=== example stitched groups ===")
    for gi in range(min(5, len(multi))):
        g = df_sorted[df_sorted["group"] == gi].sort_values("t_start")
        print(f"  group {gi}: {len(g)} fragments")
        for _, r in g.iterrows():
            rel = (r["t_start"] - df["t_start"].min()) / 1000.0
            print(
                f"     id={r['id']} t=[{rel:6.1f}s +{r['dur_s']:.1f}s] "
                f"p=[{r['p_start']:.0f}->{r['p_end']:.0f}] dir={r['dir']:+d} "
                f"lane={r['wayno']} spd={r['speed_mean']:.1f} n={r['n']}"
            )


if __name__ == "__main__":
    main()
