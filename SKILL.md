---
name: graph-match-analysis
description: Match a target venue topology graph against the repository's venue datasets using explainable partial graph matching. Use when the user says "进行图匹配", asks to match venue/topology graphs, requests a target-case ranking, or needs a graph-matching report with mandatory publication-style analysis figures, Top 20 evidence, and Top 3 mapping visualisations.
---

# 场馆拓扑图匹配分析

## 执行原则

采用两阶段可解释匹配：先比较场馆**最外形边界**，再比较内部功能与拓扑逻辑。候选可以有额外节点；测试节点缺失必须记录为未匹配并按零分处理。内部映射只在相同 `function` 内建立一对一对应，FOP 根节点 `0` 仅与 FOP 根节点对应。

以 [references/topology-matching-method.md](references/topology-matching-method.md) 作为评分规范。需要制作结果图时，同时阅读 [references/paper-figure-standard.md](references/paper-figure-standard.md)。`origin.png` 的**最大外部轮廓**是首要评分证据；只允许使用二值外形掩膜、轮廓和几何描述子，严禁把颜色、文字、材质、内部填色、图例或通用图像特征纳入评分。

## 运行依赖

三个生成脚本必须使用**同一个**具备科学计算与 Word 生成依赖的 Python 环境，先执行：

```powershell
python -m pip install -r "<skill-dir>/requirements.txt"
```

匹配需要 `scipy` 的匈牙利算法，Word 汇总需要 `python-docx`；二者不可分别遗漏。生成 Word 后仍需本地 LibreOffice 或 Word 的无界面 PDF 导出能力进行逐页渲染复核。

## 输入与预处理

1. 确认目标案例和候选案例均有 `nodes_good.csv`、`edges_good.csv` 和 `origin.png`；外形图缺失或无法提取最大外轮廓的候选必须跳过并记录原因。
2. 依次尝试 UTF-8-SIG、UTF-8、GB18030 读取 CSV，统一历史列名，并记录实际编码和字段别名。
3. 将 `node_id`、`area` 转为数值，过滤 `T/F=F` 节点，拒绝重复节点、无效 FOP 根节点和无法解析的关键字段。
4. 将 `quadrant` 解析为 0-4 的集合；缺失或全空时将方向维度标为不可用，而不是零分。
5. 清洗边：删除指向不存在节点的边、自环与重复边；验证 `weight=1` 仅连接 FOP，`weight=0.5` 不连接 FOP。将清洗统计写入 JSON 和报告。
6. 从 `origin.png` 提取最大外部轮廓，归一化后比较掩膜 IoU/Dice、轮廓距离、径向签名和长宽比/紧致度/凸实度/填充率；允许四分之一旋转和水平镜像配准，并记录最优变换。
7. 用 NetworkX 构建无向带属性图，计算 `fop_adjacent`、到 FOP 的最短路径 `depth`、`local_neighbors` 多重集合、FOP 功能构成、局部功能边签名、层级—功能签名和度分布。

## 节点映射与评分

1. 先计算外形边界得分；它是最高优先级，也进入综合得分。边界得分由掩膜 IoU 38%、轮廓相似 22%、径向签名 20%、几何描述子 20% 组成，并通过最弱证据门控抑制“局部像但整体不符”的误匹配。
2. 按 `function` 分组；为同类测试节点与候选节点计算方向、FOP 邻接、局部邻域、层级和面积节点对得分。方向缺失时从节点对权重中移除并重新归一化。
3. 使用匈牙利算法，代价为 `1 - 节点对得分`，求每个功能组的最大总相似度一对一映射。
4. 记录每个测试节点的候选节点、节点分项、目标/候选面积占比、层级、象限、未匹配状态和候选额外节点；不得合并同名但不同编号的节点。
5. 内部逻辑维度为 `direction`、`function`、`topology`、`depth`、`area`、`global`。拓扑必须额外比较 FOP 功能构成、局部功能边、层级—功能签名和度分布。
6. 默认综合权重：`boundary=0.48`、`direction=0.10`、`function=0.15`、`topology=0.13`、`depth=0.05`、`area=0.05`、`global=0.04`。严格排序顺序为：`boundary -> direction -> function -> topology -> depth -> area -> global`；默认分箱宽度 `0.02`。缺失内部维度从综合权重和排序键中移除后重新归一化，外形边界不可用时不能生成正式排名。

## 强制交付物

在用户给定的结果根目录下创建新的自包含案例目录，目录名必须**只使用目标案例路径最后一级名称**，不得添加候选库、`论文式`、`分析`或日期等后缀。例如目标目录为 `.../乌兹别克（已取整）（不含缓冲区）`、结果根目录为 `result/20260803`，则输出为：

```text
result/20260803/
└── 乌兹别克（已取整）（不含缓冲区）/
    ├── 01_匹配数据/
    │   ├── all_results.csv
    │   ├── top20_results.csv
    │   ├── top10_results.csv
    │   ├── 外形边界特征对比.csv
    │   ├── 场馆结构对比表.csv
    │   ├── 拓扑结构对比明细.csv
    │   ├── 功能区覆盖对比表.csv
    │   ├── 节点映射明细.csv
    │   ├── Top20_多维对比表.csv
    │   ├── 目标案例基准特征.json
    │   └── full_match_details.json
    ├── 02_分析图/
    │   ├── 匹配结果摘要图.png
    │   ├── 全量候选_外形-内部一致性散点图.png
    │   ├── 外形边界_Top20对比图.png
    │   ├── Top20_结构指纹分解图.png
    │   ├── 前10名_外形与内部评分分解.png
    │   ├── Top20_外形与内部排序对照.png
    │   └── Top20_排序稳定性对照.png
    ├── 03_Top3深度分析/
    │   ├── rank_XX_candidate_<id>_综合对照.png
    │   ├── rank_XX_candidate_<id>_图像复核.png
    │   ├── rank_XX_candidate_<id>_外形边界对比.png
    │   ├── rank_XX_candidate_<id>_内部逻辑对比.png
    │   ├── rank_XX_candidate_<id>_拓扑映射.png
    │   ├── rank_XX_candidate_<id>_节点映射.png
    │   └── top3_节点映射明细.csv
    └── 04_分析报告/
        ├── 匹配分析报告.md
        ├── Top10_匹配深度分析报告.docx
        └── Top10_报告图件/
```

`01_匹配数据` 必须用准确、可复算的表格拆开外形边界、功能覆盖、节点映射、FOP骨架、局部边、层级功能和全局结构，不得只给综合分；`02_分析图` 必须建立外形证据与内部证据的交叉验证；`03_Top3深度分析` 保存前三名的外形与内部专项证据；`04_分析报告` 保存 Markdown、Word 和 Word 内嵌图件。所有文件名保持上述功能性命名，禁止加上 `论文式`、`高级` 等修饰词。

所有分析图必须满足 [references/paper-figure-standard.md](references/paper-figure-standard.md) 的论文式高级图要求。这是交付条件，不是可选美化。

## 报告与验收

报告必须明确区分“外形边界相似”“内部拓扑逻辑相似”和“平面图片人工复核”。最大外部轮廓是正式评分依据；不得把颜色、文字、材质或内部填色写成外形评分依据。说明边界提取质量、最优配准、缺失字段、跳过候选、参数、排序规则和数据限制。

使用 `scripts/create_top10_word_report.py` 生成 Word 报告。每个 Top 10 案例都必须有独立小节，不能只把前 3 名放入文档。使用 `python-docx` 生成后，必须渲染为 PNG 逐页检查；若本机缺少 LibreOffice，则尝试本地 Word 的无界面 PDF 导出，并在交付时如实说明无法完成的渲染检查。

运行：

```powershell
python "<skill-dir>/scripts/validate_match_outputs.py" --result-dir "<result-root>/<目标案例名>"
```

先验证 CSV/JSON/图件完整性，再目视检查每张图的标题、图例、注释、编号、映射线和长文本。需要转换为正式 Word 文档时，保留 Markdown 源文件，并按文档生成流程完成渲染检查。

## 标准执行入口

按以下顺序使用本 skill 自带的脚本；三个脚本均只读取原始案例目录，结果仅写入新的案例结果目录：

```powershell
python "<skill-dir>/scripts/run_topology_match.py" `
  --target-dir "<target-dir>" --candidate-root "<candidate-root>" `
  --output-root "<result-root>" --task-name "<task-name>"

python "<skill-dir>/scripts/render_topology_paper_analysis.py" `
  --result-dir "<result-root>/<目标案例名>" --target-dir "<target-dir>" `
  --candidate-root "<candidate-root>"

python "<skill-dir>/scripts/create_top10_word_report.py" `
  --result-dir "<result-root>/<目标案例名>" --target-dir "<target-dir>" `
  --candidate-root "<candidate-root>"
```

`run_topology_match.py` 默认使用面积半衰减比 `3.0`、目标面积尺度 `1.0` 与严格分箱宽度 `0.02`。只有用户明确说明目标与候选面积量纲的换算关系时，才可使用 `--target-area-scale` 修改默认尺度；不得从图像估计或自动猜测尺度。

## 仓库定位

- 目标案例通常在 `图匹配算法数据/【目标案例】*/<案例>/`。
- 候选库通常在 `图匹配算法数据/【无分类】【只有good】Topology extract合并数据集/<层级>/<类别>/`。
- 提取笔记本位于 `代码/`。
- 输出优先写到现有 `result/`；不存在时才使用 `结果/`。

不要混合 L1、L1_TF、L2 或不同场馆类别。若目标或候选库不明确，列出已发现的可选目录后询问用户。
