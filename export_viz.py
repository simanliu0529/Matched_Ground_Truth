"""Export a static HTML visualization that opens without Streamlit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA

from src.preprocess import load_trajectories

ROOT = Path(__file__).resolve().parent
EMB_NPZ = ROOT / "artifacts" / "embeddings" / "embeddings.npz"
DATA_JSON = ROOT / "fiber_subset_5trajectories.json"
OUT_HTML = ROOT / "artifacts" / "viz.html"


def main() -> None:
    data = np.load(EMB_NPZ, allow_pickle=True)
    traj_ids = [str(x) for x in data["traj_ids"].tolist()]
    methods = {
        k: np.asarray(data[k], dtype=np.float32)
        for k in ("lstm_ae", "baseline", "baseline_pca")
        if k in data
    }
    trajs = load_trajectories(DATA_JSON)

    fig = make_subplots(
        rows=3,
        cols=3,
        subplot_titles=(
            "lstm_ae (PCA)",
            "baseline (PCA)",
            "baseline_pca (PCA)",
            "雷达图 lstm_ae",
            "热力图 lstm_ae",
            "速度时间线",
            "",
            "",
            "",
        ),
        specs=[
            [{"type": "scatter"}, {"type": "scatter"}, {"type": "scatter"}],
            [{"type": "polar"}, {"type": "heatmap"}, {"type": "scatter"}],
            [None, None, None],
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    # scatter PCA
    for col, (name, mat) in enumerate(methods.items(), start=1):
        xy = PCA(n_components=2, random_state=42).fit_transform(mat)
        fig.add_trace(
            go.Scatter(
                x=xy[:, 0],
                y=xy[:, 1],
                mode="markers+text",
                text=traj_ids,
                textposition="top center",
                name=name,
                showlegend=False,
            ),
            row=1,
            col=col,
        )

    # radar for lstm_ae
    mat = methods["lstm_ae"]
    use = min(12, mat.shape[1])
    lo, hi = mat[:, :use].min(0), mat[:, :use].max(0)
    span = np.where(hi - lo < 1e-8, 1.0, hi - lo)
    norm = (mat[:, :use] - lo) / span
    theta = [f"d{i}" for i in range(use)]
    for i, tid in enumerate(traj_ids):
        r = norm[i].tolist() + [float(norm[i, 0])]
        fig.add_trace(
            go.Scatterpolar(
                r=r,
                theta=theta + ["d0"],
                fill="toself",
                name=tid,
            ),
            row=2,
            col=1,
        )

    fig.add_trace(
        go.Heatmap(
            z=norm,
            x=[f"d{i}" for i in range(use)],
            y=traj_ids,
            colorscale="Viridis",
            showscale=True,
        ),
        row=2,
        col=2,
    )

    for tid, pts in trajs.items():
        t0 = float(pts[0]["TIME"])
        xs = [(float(p["TIME"]) - t0) / 1000.0 for p in pts]
        ys = [float(p["Speed"]) for p in pts]
        fig.add_trace(
            go.Scatter(x=xs, y=ys, mode="lines", name=tid),
            row=2,
            col=3,
        )

    fig.update_layout(
        title="轨迹序列特征向量对比（静态页）",
        height=1000,
        width=1400,
        legend=dict(orientation="h"),
    )
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(OUT_HTML), include_plotlyjs=True, full_html=True)
    print(f"wrote {OUT_HTML}")


if __name__ == "__main__":
    main()
