# Trajectory Embedding + Streamlit Viz Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 从 5 条光纤轨迹 JSON 提取 LSTM-AE 与统计基线特征向量，并用 Streamlit 交互对比可视化。

**Architecture:** 预处理出逐步时空特征并切窗口 → 训练 LSTM 自编码器得到窗口潜向量并均值池化为轨迹向量；并行计算整轨统计基线（PCA 投影到同维）→ 导出 embeddings → Streamlit 加载做 UMAP/雷达/热力/速度曲线。

**Tech Stack:** Python, PyTorch, NumPy, Pandas, scikit-learn, umap-learn, Streamlit, Plotly, PyYAML

---

## File Structure

| File | Responsibility |
|------|----------------|
| `config.yaml` | 超参与路径 |
| `requirements.txt` | 依赖 |
| `src/__init__.py` | 包标记 |
| `src/preprocess.py` | 加载 JSON、逐步特征、窗口、scaler |
| `src/features_baseline.py` | 整轨统计特征 |
| `src/models.py` | LSTM-AE + ClassifierHead 钩子 |
| `src/train_encode.py` | 训练、编码、导出 |
| `app.py` | Streamlit 交互页 |
| `README.md` | 使用说明 |
| `tests/test_preprocess.py` | 预处理测试 |
| `tests/test_baseline.py` | 基线特征测试 |
| `tests/test_models.py` | 模型前向测试 |

---

### Task 1: 项目脚手架与配置

**Files:**
- Create: `requirements.txt`, `config.yaml`, `src/__init__.py`, `README.md`

- [ ] 写 requirements / config / README，安装依赖

### Task 2: 预处理模块

**Files:**
- Create: `src/preprocess.py`, `tests/test_preprocess.py`

- [ ] `load_trajectories`, `points_to_features` (8维), `make_windows`, scaler, `build_dataset`
- [ ] pytest 通过

### Task 3: 统计基线

**Files:**
- Create: `src/features_baseline.py`, `tests/test_baseline.py`

- [ ] `BASELINE_NAMES` + `compute_baseline_vector`
- [ ] pytest 通过

### Task 4: LSTM-AE

**Files:**
- Create: `src/models.py`, `tests/test_models.py`

- [ ] `LSTMAE` + `ClassifierHead`
- [ ] pytest 通过

### Task 5: 训练与编码导出

**Files:**
- Create: `src/train_encode.py`

- [ ] 训练、early stop、导出 npz/csv（lstm_ae / baseline / baseline_pca）

### Task 6: Streamlit

**Files:**
- Create: `app.py`

- [ ] 散点 / 雷达 / 热力 / 速度曲线

### Task 7: 端到端验证

- [ ] pytest + train_encode + 检查 embeddings
