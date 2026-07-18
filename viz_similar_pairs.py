"""Reliable same-driver pair visualization using matplotlib PNGs (no CDN)."""

from __future__ import annotations

import argparse
import base64
import io
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from src.features_baseline import BASELINE_NAMES, compute_baseline_vector
from src.preprocess import points_to_features

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Tr_fiber.jsonl"
CAND = ROOT / "artifacts" / "same_driver" / "same_driver_candidates.csv"
OUT_HTML = ROOT / "artifacts" / "same_driver" / "similar_pairs_viz.html"
OUT_DIR = ROOT / "artifacts" / "same_driver" / "pair_plots"

FEATURE_LABELS_CN = {
    "speed_mean": "速度均值",
    "speed_std": "速度标准差",
    "speed_min": "速度最小",
    "speed_max": "速度最大",
    "speed_p25": "速度P25",
    "speed_p50": "速度中位",
    "speed_p75": "速度P75",
    "abs_dspeed_mean": "平均|Δ速|",
    "accel_ratio": "加速占比",
    "decel_ratio": "减速占比",
    "low_speed_ratio": "低速占比",
    "duration": "时长",
    "mean_dt": "平均Δt",
    "n_points": "点数",
    "n_unique_wayno": "车道数",
    "wayno_switches": "换道次数",
    "n_unique_tpoint": "检测点数",
    "main_direct_ratio": "主方向占比",
    "scope_width_mean": "Scope宽均值",
    "scope_center_std": "Scope波动",
}

COLOR_A = "#1565C0"
COLOR_B = "#E65100"


def log(msg: str) -> None:
    print(msg, flush=True)


def setup_font() -> None:
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def short_id(tid: str) -> str:
    tid = str(tid)
    return "…" + tid[-10:]


def pick_pairs(df: pd.DataFrame, n_feature: int = 4, n_cont: int = 2) -> pd.DataFrame:
    sim = df.dropna(subset=["cosine_sim"]).sort_values("cosine_sim", ascending=False)
    feat = sim[sim["reason"].astype(str).str.contains("feature_sim", na=False)]
    cont = sim[sim["reason"].astype(str).str.contains("spatiotemporal", na=False)]
    cont = cont.sort_values("cosine_sim", ascending=False)
    rows = list(feat.head(n_feature).itertuples(index=False)) + list(
        cont.head(n_cont).itertuples(index=False)
    )
    # rebuild dataframe from original columns
    out_rows = []
    seen = set()
    for part, k in ((feat, n_feature), (cont, n_cont)):
        for _, r in part.head(k).iterrows():
            key = (str(r["traj_id_a"]), str(r["traj_id_b"]))
            if key in seen:
                continue
            seen.add(key)
            out_rows.append(r)
    return pd.DataFrame(out_rows).reset_index(drop=True)


def extract_tracks(path: Path, needed: set[str]) -> dict[str, list[dict]]:
    tracks: dict[str, list[dict]] = defaultdict(list)
    n_lines = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            n_lines += 1
            if n_lines % 100000 == 0:
                log(f"  extract lines={n_lines:,} found={len(tracks)}/{len(needed)}")
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            ft = obj.get("TIME")
            sn = int(obj.get("SN") or 0)
            for p in obj.get("TDATA") or []:
                tid = p.get("ID")
                if tid is None:
                    continue
                tid = str(tid)
                if tid not in needed:
                    continue
                scope = p.get("Scope") or [0, 0]
                if isinstance(scope, (list, tuple)) and len(scope) >= 2:
                    sc = 0.5 * (float(scope[0]) + float(scope[1]))
                else:
                    sc = 0.0
                tracks[tid].append(
                    {
                        "TIME": float(p.get("TIME", ft or 0)),
                        "SN": sn,
                        "Speed": float(p.get("Speed") or 0),
                        "Wayno": float(p.get("Wayno") or 0),
                        "Tpointno": float(p.get("Tpointno") or 0),
                        "Direct": float(p.get("Direct") or 0),
                        "Scope": scope if isinstance(scope, list) else [0, 0],
                        "scope_center": sc,
                        "ID": tid,
                    }
                )
    for tid in tracks:
        tracks[tid].sort(key=lambda x: (x["TIME"], x["SN"]))
    log(f"extracted {len(tracks)} tracks")
    return tracks


def series(points: list[dict]):
    t0 = points[0]["TIME"]
    step = max(1, len(points) // 1000)
    pts = points[::step]
    t = np.array([(p["TIME"] - t0) / 1000.0 for p in pts], dtype=float)
    speed = np.array([p["Speed"] for p in pts], dtype=float)
    scope = np.array([p["scope_center"] for p in pts], dtype=float)
    tpoint = np.array([p["Tpointno"] for p in pts], dtype=float)
    return t, speed, scope, tpoint


def feature_breakdown(va, vb, ref_low, ref_high):
    span = np.where(ref_high - ref_low < 1e-8, 1.0, ref_high - ref_low)
    na = np.clip((va - ref_low) / span, 0, 1)
    nb = np.clip((vb - ref_low) / span, 0, 1)
    sim = 1.0 - np.abs(na - nb)
    return na, nb, sim


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def plot_overview(mat, ylabels, labels) -> str:
    fig, ax = plt.subplots(figsize=(14, max(3.2, 0.55 * len(ylabels) + 1.5)))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=10)
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=11)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8, color="#222")
    ax.set_title("总览：各配对 × 特征相似度（绿=更像）", fontsize=14, pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label("相似度")
    fig.tight_layout()
    return fig_to_b64(fig)


def plot_pair_bundle(
    pair_no: int,
    a: str,
    b: str,
    pts_a,
    pts_b,
    va,
    vb,
    na,
    nb,
    per_sim,
    cos_sim,
    gap_s,
    reason: str,
) -> str:
    labels = [FEATURE_LABELS_CN.get(n, n) for n in BASELINE_NAMES]
    la, lb = short_id(a), short_id(b)
    ta, sa, sca, tpa = series(pts_a)
    tb, sb, scb, tpb = series(pts_b)

    fig = plt.figure(figsize=(14, 16))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.05, 1.0, 1.35, 1.15], hspace=0.35, wspace=0.25)

    # 1 speed
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(ta, sa, color=COLOR_A, lw=2.2, label=f"A {la}")
    ax1.plot(tb, sb, color=COLOR_B, lw=2.2, label=f"B {lb}")
    ax1.set_title(
        f"配对{pair_no} 速度对比 | 余弦相似度={float(cos_sim):.4f} | 间隔={gap_s}s",
        fontsize=13,
    )
    ax1.set_xlabel("相对时间 (秒)")
    ax1.set_ylabel("速度")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=10)

    # 2 scope / tpoint
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(ta, sca, color=COLOR_A, lw=2.0, label=f"A {la}")
    ax2.plot(tb, scb, color=COLOR_B, lw=2.0, label=f"B {lb}")
    ax2.set_title("Scope 中心路径")
    ax2.set_xlabel("相对时间 (秒)")
    ax2.set_ylabel("Scope中心")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(ta, tpa, color=COLOR_A, lw=2.0, label=f"A {la}")
    ax3.plot(tb, tpb, color=COLOR_B, lw=2.0, label=f"B {lb}")
    ax3.set_title("检测点 Tpoint 路径")
    ax3.set_xlabel("相对时间 (秒)")
    ax3.set_ylabel("Tpointno")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=9)

    # 3 feature similarity bars
    order = np.argsort(per_sim)  # low at bottom
    lab_ord = [labels[i] for i in order]
    sim_ord = per_sim[order]
    colors = ["#2E7D32" if v >= 0.9 else ("#F9A825" if v >= 0.7 else "#C62828") for v in sim_ord]

    ax4 = fig.add_subplot(gs[2, 0])
    ax4.barh(range(len(lab_ord)), sim_ord, color=colors, height=0.75)
    ax4.set_yticks(range(len(lab_ord)))
    ax4.set_yticklabels(lab_ord, fontsize=9)
    ax4.set_xlim(0, 1.08)
    ax4.set_xlabel("相似度 (1=相同)")
    ax4.set_title("各维特征有多像")
    for i, v in enumerate(sim_ord):
        ax4.text(min(v + 0.02, 1.02), i, f"{v:.2f}", va="center", fontsize=8)
    ax4.grid(True, axis="x", alpha=0.25)

    # 4 side-by-side normalized values
    ax5 = fig.add_subplot(gs[2, 1])
    y = np.arange(len(lab_ord))
    h = 0.38
    ax5.barh(y - h / 2, na[order], height=h, color=COLOR_A, label=f"A {la}")
    ax5.barh(y + h / 2, nb[order], height=h, color=COLOR_B, label=f"B {lb}")
    ax5.set_yticks(y)
    ax5.set_yticklabels(lab_ord, fontsize=9)
    ax5.set_xlim(0, 1.05)
    ax5.set_xlabel("归一化特征值")
    ax5.set_title("归一化特征对比（越重合越像）")
    ax5.legend(fontsize=9, loc="lower right")
    ax5.grid(True, axis="x", alpha=0.25)

    # 5 raw feature table-like bars for top similar dims
    ax6 = fig.add_subplot(gs[3, :])
    top = np.argsort(-per_sim)[:8]
    x = np.arange(len(top))
    width = 0.36
    # show raw values normalized already
    ax6.bar(x - width / 2, na[top], width, color=COLOR_A, label=f"A {la}")
    ax6.bar(x + width / 2, nb[top], width, color=COLOR_B, label=f"B {lb}")
    ax6.set_xticks(x)
    ax6.set_xticklabels([labels[i] for i in top], rotation=25, ha="right", fontsize=10)
    ax6.set_ylim(0, 1.15)
    ax6.set_ylabel("归一化值")
    ax6.set_title("最相似的 8 个特征（数值越接近越像）")
    for i, idx in enumerate(top):
        ax6.text(i, 1.05, f"相似{per_sim[idx]:.2f}", ha="center", fontsize=8, color="#1b5e20")
    ax6.legend(fontsize=9)
    ax6.grid(True, axis="y", alpha=0.25)

    reason_cn = "特征相似" if "feature" in str(reason) else "时空衔接"
    fig.suptitle(
        f"A={a}\nB={b}  |  {reason_cn}  |  点数 {len(pts_a)}/{len(pts_b)}",
        fontsize=11,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig_to_b64(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-feature", type=int, default=4)
    ap.add_argument("--top-cont", type=int, default=2)
    ap.add_argument("--data", type=str, default=str(DATA))
    args = ap.parse_args()

    setup_font()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CAND)
    pairs = pick_pairs(df, args.top_feature, args.top_cont)
    log(f"selected {len(pairs)} pairs")
    log(pairs[["traj_id_a", "traj_id_b", "cosine_sim", "reason", "gap_s"]].to_string(index=False))

    needed = set()
    for _, r in pairs.iterrows():
        needed.add(str(r["traj_id_a"]))
        needed.add(str(r["traj_id_b"]))
    tracks = extract_tracks(Path(args.data), needed)

    all_vecs = []
    for tid, pts in tracks.items():
        if len(pts) < 5:
            continue
        feats, speeds = points_to_features(pts)
        v = compute_baseline_vector(pts, feats, speeds)
        v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        all_vecs.append(v)
    V = np.stack(all_vecs)
    ref_low, ref_high = V.min(0), V.max(0)
    labels = [FEATURE_LABELS_CN.get(n, n) for n in BASELINE_NAMES]

    cards = []
    mat = []
    ylabels = []
    summary = []

    for i, row in pairs.iterrows():
        a, b = str(row["traj_id_a"]), str(row["traj_id_b"])
        if a not in tracks or b not in tracks:
            continue
        if len(tracks[a]) < 5 or len(tracks[b]) < 5:
            continue
        feats_a, sa = points_to_features(tracks[a])
        feats_b, sb = points_to_features(tracks[b])
        va = np.nan_to_num(compute_baseline_vector(tracks[a], feats_a, sa))
        vb = np.nan_to_num(compute_baseline_vector(tracks[b], feats_b, sb))
        na, nb, per_sim = feature_breakdown(va, vb, ref_low, ref_high)

        pair_no = len(cards) + 1
        img = plot_pair_bundle(
            pair_no,
            a,
            b,
            tracks[a],
            tracks[b],
            va,
            vb,
            na,
            nb,
            per_sim,
            row.get("cosine_sim"),
            row.get("gap_s"),
            row.get("reason"),
        )
        # also save png file for convenience
        png_path = OUT_DIR / f"pair_{pair_no}.png"
        png_path.write_bytes(base64.b64decode(img))

        order = np.argsort(-per_sim)
        top_feats = "、".join(f"{labels[j]}({per_sim[j]:.2f})" for j in order[:5])
        cards.append(
            f"""
            <section class="card" id="pair-{pair_no}">
              <h2>配对 {pair_no}</h2>
              <p class="meta">
                <b>A</b> <code>{a}</code><br/>
                <b>B</b> <code>{b}</code><br/>
                余弦相似度 = <b>{float(row['cosine_sim']):.4f}</b>，
                间隔 = <b>{row['gap_s']}</b> 秒，
                最相似特征：<span class="green">{top_feats}</span>
              </p>
              <img src="data:image/png;base64,{img}" alt="pair {pair_no}"/>
            </section>
            """
        )
        mat.append(per_sim)
        ylabels.append(f"P{pair_no}:{short_id(a)}↔{short_id(b)}")
        summary.append(
            {
                "pair": pair_no,
                "traj_id_a": a,
                "traj_id_b": b,
                "cosine_sim": row["cosine_sim"],
                "gap_s": row["gap_s"],
                "reason": row["reason"],
                "top_similar_features": top_feats,
            }
        )
        log(f"rendered pair {pair_no}")

    if not cards:
        raise SystemExit("no pairs rendered")

    overview = plot_overview(np.stack(mat), ylabels, labels)
    nav = " ".join(f'<a href="#pair-{i+1}">配对{i+1}</a>' for i in range(len(cards)))

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>高相似轨迹对比</title>
<style>
body {{ margin:0; font-family:"Microsoft YaHei","Segoe UI",sans-serif; background:#eef2f6; color:#1a1a1a; }}
.wrap {{ max-width: 1100px; margin: 0 auto; padding: 20px 16px 48px; }}
h1 {{ margin: 0 0 6px; font-size: 26px; }}
.sub {{ color:#5f6b7a; margin-bottom: 14px; }}
.nav {{ position: sticky; top: 0; background: rgba(238,242,246,.96); padding: 10px 0; margin-bottom: 12px;
        border-bottom: 1px solid #d5dde6; display:flex; flex-wrap:wrap; gap:8px; }}
.nav a {{ background:#fff; border:1px solid #d5dde6; border-radius:8px; padding:6px 12px; text-decoration:none; color:#123; }}
.card {{ background:#fff; border:1px solid #d5dde6; border-radius:12px; padding:16px; margin:18px 0;
         box-shadow: 0 1px 4px rgba(0,0,0,.05); }}
.card img {{ width: 100%; height: auto; display:block; border:1px solid #eceff3; border-radius:8px; }}
.meta {{ font-size: 14px; line-height: 1.7; }}
code {{ background:#f3f6f9; padding:1px 6px; border-radius:4px; font-size:13px; }}
.green {{ color:#1b5e20; }}
.legend {{ display:flex; gap:16px; margin: 8px 0 14px; font-size:14px; }}
.dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>高相似轨迹对比（静态图清晰版）</h1>
  <p class="sub">不依赖外网图表库。每张图都是本地生成的 PNG，含速度、路径、特征相似条形图。</p>
  <div class="legend">
    <span><span class="dot" style="background:{COLOR_A}"></span>轨迹 A</span>
    <span><span class="dot" style="background:{COLOR_B}"></span>轨迹 B</span>
    <span><span class="dot" style="background:#2E7D32"></span>特征很像</span>
  </div>
  <div class="nav">{nav}</div>
  <div class="card">
    <h2>总览热力图</h2>
    <img src="data:image/png;base64,{overview}" alt="overview"/>
  </div>
  {"".join(cards)}
</div>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    pd.DataFrame(summary).to_csv(
        ROOT / "artifacts" / "same_driver" / "similar_pairs_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    log(f"wrote {OUT_HTML}")
    log(f"also saved PNGs in {OUT_DIR}")


if __name__ == "__main__":
    main()
