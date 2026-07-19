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

## 真实车辆、GPS与卡口闭环验证

先复制 `real_vehicle_truth.example.json`，按人工目视结果填写真实车牌、方向和有序光栅 ID，然后运行：

```powershell
python validate_real_vehicle.py `
  --db "I:\匹配真值0711\20260710_125600_540s-北京向\20260710_125600_540s-北京向.db" `
  --truth "真实跑车真值.json" `
  --gps "I:\匹配真值0711\20260710_125600_540s-北京向\Tr_e1_XG01.jsonl"
```

验证结果默认写入 `artifacts/real_vehicle_validation/`。候选漏斗、拒绝原因与消融设计见 `docs/trajectory-stitching-audit.md`。

已知车牌和单车 GPS 时，可先自主召回光栅 ID，再对后继轨迹排序：

```powershell
python match_gps_to_raster.py `
  --db "路径\北京向.db" `
  --gps "20260710_gpx_5Hz.csv" `
  --plate "鄂AFQ6518" `
  --source-track "初始召回排名第一的光栅ID" `
  --direction 2
```

鄂AFQ6518 的本次验证说明见 `docs/real-vehicle-gps-validation-e-afq6518.md`。

数据库拼接前端现在采用两阶段门禁：首次打开只展示鄂AFQ6518 的 GPS、两段光栅轨迹、卡口抓拍与时间差；人工勾选并确认验证通过后，才启用“加载并拼接其他轨迹”。前端不再在首次打开时自动执行全库拼接。

## 核心代码

- `src/trajectory_stitching.py`：三层 profile、物理漏斗和 DAG 全局优化。
- `src/edge_scorer.py`：困难负样本、逻辑回归概率及规则回退。
- `src/stitch_validation.py`：真实轨迹切割和边级验证指标。
- `stitch_db_pipeline.py`：数据库加载、训练、全库推理和链质量计算。
