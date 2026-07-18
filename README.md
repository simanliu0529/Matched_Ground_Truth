# 轨迹连续观测拼接

本项目判断两段轨迹是否属于同一车辆的连续观测。核心证据是断点运动学连续性，局部行为形态和全段风格只作为辅助证据。

## 两个入口

推荐同时启动两个独立 URL：

```powershell
python launch_apps.py
```

- 数据库拼接：`http://localhost:8501`
- 真实切割验证：`http://localhost:8502`

两个页面使用相同的特征提取、边评分、物理约束和 DAG 拼接核心；验证页使用真实轨迹切割真值单独报告准确率、召回率和 F1。

### 1. 真实轨迹切割验证

```powershell
streamlit run stitch_validation_app.py
```

从 `artifacts/fragments_slice.pkl` 选择真实长轨迹，随机挖去盲区并重新拼接。页面展示：

- 拼接边准确率、召回率、F1；
- 真值与切割碎片的里程—时间图；
- 断点运动学、局部行为、全段风格和车道/方向质量雷达图；
- 真值及各碎片的运动统计特征雷达图。

### 2. 数据库全量拼接

```powershell
streamlit run stitch_db_app.py
```

训练阶段从已有真实轨迹内部切割构造监督样本；推理阶段直接处理数据库中的原始 `track_id`，不会再次人为切碎。结果包含：

- 多重时空与物理约束下的非重叠长链；
- 没有可靠前驱/后继的单条轨迹链；
- 每条链的里程—时间拼接图、断点质量雷达图和连续性明细；
- 链编辑以及 JSON 保存/加载。

数据库需要包含 `tracks` 和 `fiber_points` 表。字段映射见 `stitch_db_pipeline.py`。

## 安装与检查

```powershell
pip install -r requirements.txt
python -m pytest -q
python -m compileall -q .
```

## 核心代码

- `src/trajectory_stitching.py`：三层 profile、物理漏斗和 DAG 全局优化。
- `src/edge_scorer.py`：困难负样本、逻辑回归概率及规则回退。
- `src/stitch_validation.py`：真实轨迹切割和边级验证指标。
- `stitch_db_pipeline.py`：数据库加载、训练、全库推理和链质量计算。
