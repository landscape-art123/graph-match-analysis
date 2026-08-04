# 仓库图匹配约定

## 输入位置

目标案例通常在 `图匹配算法数据/【目标案例】一个体育场一个体育馆/`；每个案例包含 `nodes_good.csv`、`edges_good.csv` 和可选的 `origin.png`。

候选库通常在 `图匹配算法数据/【无分类】【只有good】Topology extract合并数据集/` 的 `L1`、`L1_TF` 或 `L2` 下。一次运行只能选择一个明确层级和场馆类别。

## CSV 字段

- 节点：`node_id`、`function`、`area`、`quadrant`、`T/F`；可选字段包括 `area_percent`、`centroid`、`perimeter`、`aspect_ratio`、`corner_count`、`distance_to_fop`。
- 边：`source`、`target`、`weight`；可选 `distance`、`source_function`、`target_function`。
- FOP：`node_id=0` 且 `function=FOP`，必须唯一。

`T/F` 只筛选节点，不能用于推断 FOP 邻接。FOP 邻接只由 `edges_good.csv` 中 `weight=1` 的边判断；`weight=0.5` 是非 FOP 节点的局部边。

## 结果目录

新输出置于 `result/YYYYMMDD/<目标案例名>/`，其中 `<目标案例名>` 必须与目标目录最后一级名称完全一致，不能添加候选库、`论文式`、`高级` 或其他后缀。该目录固定分为 `01_匹配数据/`、`02_分析图/`、`03_Top3深度分析/` 和 `04_分析报告/`：分别保存可追溯评分数据、全局高级图、Top3 节点映射证据及 Markdown/Word 报告。`origin.png` 的最大外部轮廓进入首要外形评分；平面颜色、文字、材质与内部填色只能用于人工复核，不能进入评分。

## 当前数据的兼容性

部分历史 CSV 缺少 `quadrant`。此时方向维度不可用，应在参数、报告、图例和排序中显式删除并重新归一化，而不是用图像或 `centroid` 代替方向分数。
