"""Train LSTM-AE, encode trajectories, export embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset

from src.features_baseline import BASELINE_NAMES, compute_baseline_vector
from src.models import LSTMAE, masked_mse
from src.preprocess import build_dataset


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_labels(path: str | Path | None, traj_ids: list[str]) -> dict[str, str]:
    labels = {tid: "" for tid in traj_ids}
    if not path:
        return labels
    p = Path(path)
    if not p.exists():
        return labels
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    for tid in traj_ids:
        if tid in raw and raw[tid] is not None:
            labels[tid] = str(raw[tid])
    return labels


def train_model(
    model: LSTMAE,
    loader: DataLoader,
    epochs: int,
    lr: float,
    patience: int,
    device: torch.device,
) -> list[float]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss = float("inf")
    best_state = None
    wait = 0
    history: list[float] = []

    model.train()
    for epoch in range(1, epochs + 1):
        total = 0.0
        n = 0
        for xb, mb in loader:
            xb = xb.to(device)
            mb = mb.to(device)
            opt.zero_grad()
            recon, _ = model(xb, mb)
            loss = masked_mse(recon, xb, mb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(xb)
            n += len(xb)
        avg = total / max(n, 1)
        history.append(avg)
        print(f"epoch {epoch:03d}  loss={avg:.6f}")
        if avg + 1e-8 < best_loss:
            best_loss = avg
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"early stop at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


@torch.no_grad()
def encode_windows(
    model: LSTMAE,
    windows_x: np.ndarray,
    windows_m: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    zs: list[np.ndarray] = []
    for i in range(0, len(windows_x), batch_size):
        xb = torch.from_numpy(windows_x[i : i + batch_size]).float().to(device)
        mb = torch.from_numpy(windows_m[i : i + batch_size]).float().to(device)
        z = model.encode(xb, mb)
        zs.append(z.cpu().numpy())
    if not zs:
        return np.zeros((0, model.latent_dim), dtype=np.float32)
    return np.concatenate(zs, axis=0)


def pool_by_traj(
    z_windows: np.ndarray, window_traj_idx: np.ndarray, n_traj: int
) -> np.ndarray:
    d = z_windows.shape[1] if len(z_windows) else 0
    out = np.zeros((n_traj, d), dtype=np.float32)
    for i in range(n_traj):
        mask = window_traj_idx == i
        if mask.any():
            out[i] = z_windows[mask].mean(axis=0)
    return out


def embeddings_to_frames(
    traj_ids: list[str],
    method_vectors: dict[str, np.ndarray],
    labels: dict[str, str],
) -> pd.DataFrame:
    rows = []
    for method, mat in method_vectors.items():
        for i, tid in enumerate(traj_ids):
            row = {
                "traj_id": tid,
                "method": method,
                "label": labels.get(tid, ""),
            }
            for j, v in enumerate(mat[i]):
                row[f"dim_{j}"] = float(v)
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LSTM-AE and export embeddings")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(__file__).resolve().parents[1]
    data_path = root / cfg["data_path"]
    art = root / cfg.get("artifacts_dir", "artifacts")
    (art / "checkpoints").mkdir(parents=True, exist_ok=True)
    (art / "scalers").mkdir(parents=True, exist_ok=True)
    (art / "embeddings").mkdir(parents=True, exist_ok=True)

    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    ds = build_dataset(
        data_path,
        window_size=int(cfg["window_size"]),
        stride=int(cfg["stride"]),
    )
    traj_ids = ds["traj_ids"]
    labels = load_labels(cfg.get("labels_path"), traj_ids)
    print(f"trajectories={len(traj_ids)} windows={len(ds['windows_x'])}")

    joblib.dump(ds["scaler"], art / "scalers" / "feature_scaler.joblib")

    x = torch.from_numpy(ds["windows_x"]).float()
    m = torch.from_numpy(ds["windows_m"]).float()
    loader = DataLoader(
        TensorDataset(x, m),
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
    )

    model = LSTMAE(
        input_dim=ds["windows_x"].shape[-1],
        hidden_size=int(cfg["hidden_size"]),
        latent_dim=int(cfg["latent_dim"]),
        num_layers=int(cfg["num_layers"]),
    ).to(device)

    train_model(
        model,
        loader,
        epochs=int(cfg["epochs"]),
        lr=float(cfg["lr"]),
        patience=int(cfg["early_stop_patience"]),
        device=device,
    )

    ckpt_path = art / "checkpoints" / "lstm_ae.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "input_dim": ds["windows_x"].shape[-1],
                "hidden_size": int(cfg["hidden_size"]),
                "latent_dim": int(cfg["latent_dim"]),
                "num_layers": int(cfg["num_layers"]),
            },
        },
        ckpt_path,
    )
    print(f"saved {ckpt_path}")

    z_win = encode_windows(
        model, ds["windows_x"], ds["windows_m"], device, batch_size=int(cfg["batch_size"])
    )
    lstm_vecs = pool_by_traj(z_win, ds["window_traj_idx"], len(traj_ids))

    baseline_mat = []
    for tid in traj_ids:
        vec = compute_baseline_vector(
            ds["points_by_id"][tid],
            ds["feats_by_id"][tid],
            ds["speeds_by_id"][tid],
        )
        baseline_mat.append(vec)
    baseline_mat = np.stack(baseline_mat, axis=0)

    latent_dim = int(cfg["latent_dim"])
    n_comp = min(latent_dim, baseline_mat.shape[0], baseline_mat.shape[1])
    pca = PCA(n_components=n_comp, random_state=int(cfg["seed"]))
    baseline_pca_raw = pca.fit_transform(baseline_mat)
    if n_comp < latent_dim:
        pad = np.zeros((len(traj_ids), latent_dim - n_comp), dtype=np.float32)
        baseline_pca = np.concatenate(
            [baseline_pca_raw.astype(np.float32), pad], axis=1
        )
    else:
        baseline_pca = baseline_pca_raw.astype(np.float32)
    joblib.dump(pca, art / "scalers" / "baseline_pca.joblib")

    method_vectors = {
        "lstm_ae": lstm_vecs.astype(np.float32),
        "baseline": baseline_mat.astype(np.float32),
        "baseline_pca": baseline_pca,
    }

    np.savez_compressed(
        art / "embeddings" / "embeddings.npz",
        traj_ids=np.array(traj_ids),
        lstm_ae=method_vectors["lstm_ae"],
        baseline=method_vectors["baseline"],
        baseline_pca=method_vectors["baseline_pca"],
        baseline_names=np.array(BASELINE_NAMES),
        labels=np.array([labels[t] for t in traj_ids]),
    )

    df = embeddings_to_frames(traj_ids, method_vectors, labels)
    csv_path = art / "embeddings" / "embeddings.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"saved {csv_path} rows={len(df)}")
    print("done.")


if __name__ == "__main__":
    main()
