# 轨迹序列特征向量提取与交互可视化 — 设计说明

**日期：** 2026-07-13  
**数据：** `fiber_subset_5trajectories.json`（5 条车辆时空轨迹）  
**目标：** 无监督时空序列表征 + 统计基线对照 + Streamlit 交互对比；预留标签接口

---

## 1. 背景与目标

从光纤/检测点轨迹 JSON 中，为每条车辆轨迹生成可对比的特征向量，并通过本地交互页观察：

- 多条轨迹在嵌入空间中的相对位置（UMAP / t-SNE）
- 多维特征向量本身的差异（雷达图 / 热力图）
- 原始运动曲线与表征结果的对应关系（速度时间线）

当前无标签，采用无监督训练；接口预留，便于日后接入分类/检索任务。

**成功标准：**

1. 每条轨迹至少得到两套向量：`lstm_ae` 与 `baseline`
2. 本地可启动 Streamlit，选轨迹、选方法、看散点/雷达/热力/速度曲线
3. 向量可导出为 `.npz` / `.csv`，含 `traj_id`、`method`、可选 `label`
4. 训练在「窗口级」完成，编码在「轨迹级」输出，流程可复现（固定随机种子）

---

## 2. 数据与特征

### 2.1 输入结构

JSON 顶层为 `{车牌/轨迹ID: [点, ...]}`。每个点字段：

| 字段 | 用途 |
|------|------|
| `TIME` | 时间戳 → Δt |
| `SN` | 序号 → ΔSN |
| `Speed` | 速度（核心运动特征） |
| `Wayno` | 车道/路段编号（空间） |
| `Tpointno` | 检测点编号（空间序列） |
| `Direct` | 方向 |
| `Scope` | `[start, end]` → 中心、宽度 |
| `Type` | 类型（若几乎恒定则作常量或丢弃） |
| `ID` | 车辆内部 ID（与顶层 key 对应，编码时用顶层 key） |

### 2.2 逐步特征（默认）

每步拼接为向量（训练前按训练集做 StandardScaler / MinMax）：

- 运动：`Speed`，`ΔSpeed`，`Δt`（归一化）
- 空间：`Wayno`（可嵌入或标准化）、`Direct`、`Scope_center`、`Scope_width`
- 可选：`Tpointno` 差分（路径推进）

缺失或异常值：前向填充；Δt≤0 时置为中位数。

### 2.3 窗口切片

- 窗口长度 `W`（默认 64），步长 `S`（默认 16）
- 过短轨迹（`< W`）左侧 padding 或整段使用并 mask
- 窗口用于 LSTM-AE 训练与编码；轨迹级向量由该轨所有窗口向量 **均值池化**（可选注意力，一期不做）

---

## 3. 表征方法

### 3.1 LSTM 自编码器（主方法 `lstm_ae`）

- **Encoder：** 1–2 层 LSTM，隐状态最终步 → 线性层 → 潜向量 `z ∈ R^D`（默认 `D=32`）
- **Decoder：** 潜向量展开后 LSTM 重建逐步特征序列
- **损失：** MSE（可对 mask 位置忽略）
- **训练：** 仅窗口样本；早停；保存 `checkpoints/lstm_ae.pt` 与 scaler
- **轨迹向量：** 该轨所有窗口 `z` 的均值 → `v_dl ∈ R^D`

小样本说明：整轨仅 5 条，依赖窗口增强；结果侧重「可演示的科研流程与可对比结构」，不宣称大规模泛化。

### 3.2 统计基线（对照 `baseline`）

整轨手工特征，默认约 20–40 维，例如：

- 速度：mean / std / min / max / p25 / p50 / p75
- 运动：平均 |ΔSpeed|、加速/减速占比、低速占比
- 时间：总时长、平均 Δt、点数
- 空间：唯一 `Wayno` 数、`Wayno` 切换次数、唯一 `Tpointno` 数、主方向占比、Scope 宽度均值

可选：用 PCA 或线性层投影到与 `D` 相同维度，便于雷达图并排；原始高维基线也保留导出。

### 3.3 标签预留

- 导出表增加可选列 `label`（默认空）
- 模型侧预留 `ClassifierHead(z → logits)`，默认不训练
- 配置项 `supervised: false`；日后改为 true 并提供 `{traj_id: label}` 即可接上

---

## 4. 交互可视化（Streamlit）

单页应用 `app.py`，侧栏控制：

- 选择轨迹（多选，默认全选 5 条）
- 表征方法：`lstm_ae` / `baseline` / 两者对比
- 降维：UMAP 或 t-SNE（2D）
- 向量维度子集（可选，用于雷达图）

主区图表：

1. **2D 嵌入散点**：点=轨迹，hover 显示 ID；两方法可并排或同图不同标记
2. **雷达图 / 平行坐标**：所选轨迹的向量维度对比
3. **热力图**：轨迹 × 维度
4. **速度时间线**：原始 Speed 曲线对照，帮助解释嵌入差异

不要求登录；本地 `streamlit run app.py` 即可。

---

## 5. 工程结构

```
做特征向量/
├── fiber_subset_5trajectories.json
├── requirements.txt
├── README.md
├── config.yaml                 # W, S, D, epochs, seed 等
├── src/
│   ├── preprocess.py           # 解析、特征、窗口、scaler
│   ├── models.py               # LSTM-AE、基线、ClassifierHead 钩子
│   ├── train_encode.py         # 训练 + 编码导出
│   └── features_baseline.py    # 统计特征
├── app.py                      # Streamlit
├── artifacts/
│   ├── scalers/
│   ├── checkpoints/
│   └── embeddings/             # embeddings.npz / embeddings.csv
└── docs/superpowers/specs/
    └── 2026-07-13-trajectory-embedding-design.md
```

依赖（核心）：`torch`、`numpy`、`pandas`、`scikit-learn`、`umap-learn`、`streamlit`、`plotly`、`pyyaml`。

---

## 6. 数据流（端到端）

```
JSON
 → preprocess（逐步特征 + 窗口）
 → train LSTM-AE（窗口重建）
 → encode（窗口 z → 轨迹均值）∥ baseline 统计
 → artifacts/embeddings
 → Streamlit 加载向量 + 原始轨迹 → 交互图
```

命令约定：

```bash
python -m src.train_encode --config config.yaml
streamlit run app.py
```

---

## 7. 错误处理与边界

- JSON 缺字段：跳过该点或整轨报错并列出缺失 key
- 轨迹过短：padding + mask；基线仍可算
- 未训练就开 app：提示先跑 `train_encode`，或仅展示 baseline（若已算）
- 随机种子写入 config，保证重跑一致

---

## 8. 非目标（本期不做）

- 真实大规模路网预训练 / 在线服务
- 复杂注意力池化、对比学习主流程（可作后续）
- 地图底图地理可视化（当前无经纬度；Scope/Tpoint 非 GPS）
- 自动调参平台

---

## 9. 测试要点

- 预处理：5 轨加载成功；窗口数 > 0
- 训练：损失下降；checkpoint 可加载
- 编码：输出 5×D 的 `lstm_ae` 与 5×F 的 `baseline`
- App：能切换方法并渲染四类图，无崩溃

---

## 10. 决策摘要

| 项 | 选择 |
|----|------|
| 目标 | 科研向无监督表征 + 交互可视化 |
| 主模型 | LSTM 自编码器（窗口训练） |
| 对照 | 整轨统计基线 |
| 向量维 | 默认 D=32 |
| UI | Streamlit + Plotly |
| 标签 | 导出列 + ClassifierHead 钩子，默认关闭 |
