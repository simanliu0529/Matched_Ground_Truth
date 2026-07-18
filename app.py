"""Streamlit interactive visualization for trajectory embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src.preprocess import load_trajectories

ROOT = Path(__file__).resolve().parent
EMB_NPZ = ROOT / "artifacts" / "embeddings" / "embeddings.npz"
EMB_CSV = ROOT / "artifacts" / "embeddings" / "embeddings.csv"
DATA_JSON = ROOT / "fiber_subset_5trajectories.json"


@st.cache_data
def load_embeddings(_npz_mtime: float, _csv_mtime: float):
    if EMB_NPZ.exists():
        data = np.load(EMB_NPZ, allow_pickle=True)
        traj_ids = [str(x) for x in data["traj_ids"].tolist()]
        methods = {}
        for key in ("lstm_ae", "baseline", "baseline_pca"):
            if key in data:
                methods[key] = np.asarray(data[key], dtype=np.float32)
        labels = (
            [str(x) for x in data["labels"].tolist()]
            if "labels" in data
            else [""] * len(traj_ids)
        )
        return traj_ids, methods, labels
    if EMB_CSV.exists():
        df = pd.read_csv(EMB_CSV)
        traj_ids = list(dict.fromkeys(df["traj_id"].astype(str).tolist()))
        methods = {}
        for method, g in df.groupby("method"):
            g = g.set_index("traj_id").loc[traj_ids]
            dim_cols = [c for c in g.columns if str(c).startswith("dim_")]
            methods[str(method)] = g[dim_cols].to_numpy(dtype=np.float32)
        labels = [""] * len(traj_ids)
        return traj_ids, methods, labels
    return None, None, None


@st.cache_data
def load_speeds(_json_mtime: float):
    if not DATA_JSON.exists():
        return {}
    trajs = load_trajectories(DATA_JSON)
    out = {}
    for tid, pts in trajs.items():
        speeds = [float(p["Speed"]) for p in pts]
        times = [float(p["TIME"]) for p in pts]
        t0 = times[0] if times else 0.0
        rel = [(t - t0) / 1000.0 for t in times]
        out[tid] = {"t": rel, "speed": speeds}
    return out


def reduce_2d(mat: np.ndarray, method: str, seed: int = 42) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float64)
    if len(mat) == 0:
        return np.zeros((0, 2))
    if len(mat) == 1:
        return np.zeros((1, 2))

    # Prefer PCA for tiny samples — fast and stable in the browser.
    if method == "PCA" or len(mat) <= 3:
        n_comp = min(2, mat.shape[1], len(mat))
        xy = PCA(n_components=n_comp, random_state=seed).fit_transform(mat)
        if n_comp == 1:
            xy = np.column_stack([xy[:, 0], np.zeros(len(mat))])
        return xy

    if method == "UMAP":
        try:
            import umap

            n_neighbors = max(2, min(5, len(mat) - 1))
            reducer = umap.UMAP(
                n_components=2,
                random_state=seed,
                n_neighbors=n_neighbors,
            )
            return reducer.fit_transform(mat)
        except Exception:
            pass

    perplexity = max(1.0, min(5.0, float(len(mat) - 1)))
    return TSNE(
        n_components=2,
        random_state=seed,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
    ).fit_transform(mat)


def minmax_rows(mat: np.ndarray) -> np.ndarray:
    lo = mat.min(axis=0)
    hi = mat.max(axis=0)
    span = np.where(hi - lo < 1e-8, 1.0, hi - lo)
    return (mat - lo) / span


def _chart(fig) -> None:
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="轨迹特征向量可视化",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("轨迹序列特征向量对比")
    st.caption("LSTM 自编码器 vs 统计基线 · 本地交互可视化")

    npz_mtime = EMB_NPZ.stat().st_mtime if EMB_NPZ.exists() else 0.0
    csv_mtime = EMB_CSV.stat().st_mtime if EMB_CSV.exists() else 0.0
    traj_ids, methods, labels = load_embeddings(npz_mtime, csv_mtime)
    if traj_ids is None:
        st.error("未找到 embeddings。")
        st.code("python -m src.train_encode --config config.yaml")
        st.stop()

    json_mtime = DATA_JSON.stat().st_mtime if DATA_JSON.exists() else 0.0
    speeds = load_speeds(json_mtime)
    method_names = list(methods.keys())

    with st.sidebar:
        st.header("控制面板")
        selected = st.multiselect("轨迹", traj_ids, default=traj_ids)
        view_mode = st.selectbox(
            "表征方法",
            ["对比"] + method_names,
            index=0,
        )
        reduce_method = st.selectbox("降维", ["PCA", "t-SNE", "UMAP"], index=0)
        max_radar_dims = st.slider("雷达图最大维度数", 4, 32, 12)

    if not selected:
        st.info("请至少选择一条轨迹")
        st.stop()

    sel_idx = [traj_ids.index(t) for t in selected]
    sel_labels = {traj_ids[i]: labels[i] for i in sel_idx}

    st.subheader("嵌入空间（2D）")
    if view_mode == "对比":
        cols = st.columns(len(method_names))
        for col, mname in zip(cols, method_names):
            with col:
                mat = methods[mname][sel_idx]
                xy = reduce_2d(mat, reduce_method)
                fig = px.scatter(
                    x=xy[:, 0],
                    y=xy[:, 1],
                    text=selected,
                    title=mname,
                    labels={"x": "dim1", "y": "dim2"},
                )
                fig.update_traces(textposition="top center", marker=dict(size=12))
                fig.update_layout(height=360, margin=dict(l=20, r=20, t=40, b=20))
                _chart(fig)
    else:
        mat = methods[view_mode][sel_idx]
        xy = reduce_2d(mat, reduce_method)
        hover = [f"{t} | label={sel_labels[t]}" for t in selected]
        fig = px.scatter(
            x=xy[:, 0],
            y=xy[:, 1],
            text=selected,
            hover_name=hover,
            title=view_mode,
            labels={"x": "dim1", "y": "dim2"},
        )
        fig.update_traces(textposition="top center", marker=dict(size=14))
        fig.update_layout(height=420)
        _chart(fig)

    radar_method = (
        "lstm_ae"
        if view_mode == "对比" and "lstm_ae" in methods
        else (view_mode if view_mode != "对比" else method_names[0])
    )
    mat = methods[radar_method][sel_idx]
    use_dims = min(max_radar_dims, mat.shape[1])
    mat_show = minmax_rows(mat[:, :use_dims])

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"雷达图（{radar_method}，前 {use_dims} 维）")
        fig_r = go.Figure()
        theta = [f"d{i}" for i in range(use_dims)] + ["d0"]
        for i, tid in enumerate(selected):
            r = mat_show[i].tolist() + [float(mat_show[i, 0])]
            fig_r.add_trace(
                go.Scatterpolar(r=r, theta=theta, fill="toself", name=tid)
            )
        fig_r.update_layout(
            height=420,
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        )
        _chart(fig_r)

    with c2:
        st.subheader(f"热力图（{radar_method}）")
        fig_h = px.imshow(
            mat_show,
            labels=dict(x="维度", y="轨迹", color="归一化值"),
            x=[f"d{i}" for i in range(use_dims)],
            y=selected,
            aspect="auto",
            color_continuous_scale="Viridis",
        )
        fig_h.update_layout(height=420)
        _chart(fig_h)

    st.subheader("原始速度时间线")
    fig_s = go.Figure()
    for tid in selected:
        if tid not in speeds:
            continue
        fig_s.add_trace(
            go.Scatter(
                x=speeds[tid]["t"],
                y=speeds[tid]["speed"],
                mode="lines",
                name=tid,
            )
        )
    fig_s.update_layout(
        height=360,
        xaxis_title="相对时间 (s)",
        yaxis_title="Speed",
    )
    _chart(fig_s)

    with st.expander("向量表预览"):
        if EMB_CSV.exists():
            st.dataframe(pd.read_csv(EMB_CSV), width="stretch")


main()
