"""Stream a time slice from the large JSONL and group points by trajectory ID.

The raw file ``Tr_fiber.jsonl`` is a stream of frames::

    {"TIME": ms, "DEVICEIP": ip, "TDATA": [{"ID":.., "Tpointno":.., "Speed":..,
                                            "Wayno":.., "Direct":.., "Carnumber":..}, ...]}

``Carnumber`` is noisy (jitters per frame) and must be ignored. ``ID`` is the
stable per-passage trajectory identifier. We group all points by ``ID`` within
the first ``window_ms`` milliseconds and cache them for the stitching step.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "Tr_fiber.jsonl"
DEFAULT_OUT = ROOT / "artifacts" / "fragments_slice.pkl"


def extract_slice(
    src: Path,
    out: Path,
    window_ms: int = 600_000,
    max_lines: int | None = None,
) -> dict:
    raw: dict[str, list[tuple]] = defaultdict(list)
    t0: int | None = None
    devices: set[str] = set()
    n_lines = 0
    n_points = 0

    with open(src, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_lines is not None and i >= max_lines:
                break
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            t = int(obj["TIME"])
            if t0 is None:
                t0 = t
            if t - t0 > window_ms:
                break
            devices.add(obj.get("DEVICEIP"))
            n_lines += 1
            dev = obj.get("DEVICEIP")
            for p in obj.get("TDATA", []):
                pid = str(p["ID"])
                raw[pid].append(
                    (
                        t,
                        int(p["Tpointno"]),
                        float(p["Speed"]),
                        int(p["Wayno"]),
                        int(p["Direct"]),
                        dev,
                    )
                )
                n_points += 1

    fragments: dict[str, dict] = {}
    for pid, recs in raw.items():
        recs.sort(key=lambda r: r[0])
        # de-duplicate identical timestamps (keep first) to keep motion clean
        seen_t = set()
        dedup = []
        for r in recs:
            if r[0] in seen_t:
                continue
            seen_t.add(r[0])
            dedup.append(r)
        arr_t = np.array([r[0] for r in dedup], dtype=np.int64)
        arr_p = np.array([r[1] for r in dedup], dtype=np.int64)
        arr_v = np.array([r[2] for r in dedup], dtype=np.float32)
        arr_w = np.array([r[3] for r in dedup], dtype=np.int16)
        arr_d = np.array([r[4] for r in dedup], dtype=np.int8)
        dev = dedup[0][5] if dedup else None
        fragments[pid] = {
            "t": arr_t,
            "p": arr_p,
            "v": arr_v,
            "w": arr_w,
            "d": arr_d,
            "device": dev,
        }

    meta = {
        "t0": t0,
        "window_ms": window_ms,
        "n_lines": n_lines,
        "n_points": n_points,
        "n_fragments": len(fragments),
        "devices": sorted(str(d) for d in devices),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"fragments": fragments, "meta": meta}, f, protocol=4)

    print("=== slice extracted ===")
    for k, v in meta.items():
        print(f"  {k}: {v}")
    lens = np.array([len(v["t"]) for v in fragments.values()])
    if len(lens):
        print(
            f"  fragment length: min={lens.min()} median={int(np.median(lens))} "
            f"max={lens.max()} mean={lens.mean():.1f}"
        )
    print(f"  saved -> {out}")
    return {"fragments": fragments, "meta": meta}


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract a time slice grouped by ID")
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--window-min", type=float, default=10.0, help="minutes to keep")
    ap.add_argument("--max-lines", type=int, default=None)
    args = ap.parse_args()
    extract_slice(
        Path(args.src),
        Path(args.out),
        window_ms=int(args.window_min * 60_000),
        max_lines=args.max_lines,
    )


if __name__ == "__main__":
    main()
