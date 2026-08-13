---
name: graph-match-analysis
description: Taskbook-led architectural precedent matching for stadiums, gymnasiums, arenas, and other venue topology graphs. Use when the user asks to “进行图匹配”, match a design brief/任务书 and target CSV against an existing case library, rank Top15 precedents, evaluate area/function/FOP relationships/circulation/topology, inspect candidate origin and raw topology images, produce A–E weight-amplified design views, allow no strong prototype, or create publication-style PNG and Word evidence for architects.
---

# 任务书驱动的场馆案例图匹配

## 目标

帮助建筑师从设计任务书和初步功能拓扑 CSV 中快速筛选可借鉴案例。把“建筑设计可迁移性”作为最终目标，不要把图论相似度、图像相似度或单一综合分当作结论本身。

默认采用“任务书约束 + CSV可计算证据”的五维匹配。只在用户明确要求旧版外轮廓匹配，且目标与候选确有同语义、同尺度轮廓时，才使用边界优先旧流程。

## 首要原则

1. 先确认项目类型、目标 CSV 范围、候选库层级和根节点语义，再评分。
2. 优先使用目标 CSV 中已经换算为 `m`、`m²` 的数值；不得从图片猜测尺度，不得自动缩放。
3. 完整阅读任务书，提取面积、容量、功能、关键关系、流线、场地和专项要求；逐条记录证据位置。
4. 将任务书总建筑面积与目标 CSV 局部功能面积分开。若范围不同，只记录差异，不得用总建筑面积强行缩放局部 CSV。
5. 若目标 FOP 表示比赛场地，而候选根节点表示 `FOP Buffer` 代理，只比较根节点关系，不比较两者面积。
6. `origin.png` 默认只用于匹配成功后的人工复核、案例定位和统一索引，不参与正式得分。
7. 优先回查候选文件夹中的 `node_with_edge_and_origin.png` 与 `node_with_edge_good.png`；它们是原始拓扑证据，不参与正式得分，但必须进入Top15索引、Top3诊断和Word复核。
8. 目标没有原平面图时，只能由目标CSV生成“逻辑拓扑图”，并明确标注其不代表场地轮廓、平面坐标或入口方向。
9. 始终输出 Top15 强权重排序，但允许全部候选都不满足直接原型条件。
10. A–E 是五种设计视角，不是优劣等级：A面积、B功能、C拓扑、D FOP层级、E全局结构。

详细评分公式必须读取 [references/taskbook-led-matching-method.md](references/taskbook-led-matching-method.md)。处理 CSV、边和节点映射时读取 [references/topology-matching-method.md](references/topology-matching-method.md)。建立任务书画像时读取 [references/taskbook-profile-schema.md](references/taskbook-profile-schema.md)。生成交付物时读取 [references/delivery-contract.md](references/delivery-contract.md) 与 [references/paper-figure-standard.md](references/paper-figure-standard.md)。定位项目目录时读取 [references/repository-layout.md](references/repository-layout.md)。

## 标准流程

### 1. 检查输入

确认：

- 目标目录含 `nodes_good.csv`、`edges_good.csv`；`origin.png` 可选但建议保留。
- 候选库每个案例含 `nodes_good.csv`、`edges_good.csv`；成功候选应有 `origin.png`。
- 正式可视化候选还应有 `node_with_edge_and_origin.png` 与 `node_with_edge_good.png`；缺失时允许保留数值排名，但必须标记“原始拓扑证据缺失”，不得用重绘图冒充源文件。
- 任务书为 `.docx`、`.pdf` 或可读取文本；没有任务书时仍建立“CSV-only临时画像”，并明确缺失。
- 一次运行只使用一个候选层级和一个场馆类型，不要混合 `L1`、`L1_TF`、`L2`、体育馆和体育场。

读取 CSV 时依次尝试 UTF-8-SIG、UTF-8、GB18030。过滤 `T/F=F`，清理失效端点、自环和重复边，验证唯一根节点和边权语义。缺失字段标为 unavailable，不得用零分或图片推断代替。

### 2. 提取并解释任务书

对 DOCX 先运行：

```powershell
python "<skill-dir>/scripts/extract_taskbook.py" `
  --input "<taskbook.docx>" --output "<working-dir>/taskbook_raw.json"
```

对 PDF 任务书使用 PDF 工具逐页提取文本与关键页截图，并保留页码证据；不要把 PDF 强行交给 DOCX 提取脚本。

完整阅读提取后的段落、表格和媒体索引，再生成 `taskbook_profile.json`。不要只做关键词计数。至少判断：

- 项目类型、建设规模、地上/地下建筑面积、层数、座席和场地工艺；
- 目标 CSV 对应任务书的全项目、单体、分馆还是竞赛核心局部；
- 必需功能及最低数量；
- 必须与 FOP/缓冲根节点直接联系的功能；
- 各类人流、物流和竞赛流线的短捷/分离要求；
- 可计算、仅可代理、只能人工复核的要求；
- 场地轮廓是否真的可从任务书中提取为几何数据。

按 [references/taskbook-profile-schema.md](references/taskbook-profile-schema.md) 建立画像。每项要求保留原文摘要、章节/表格位置、硬约束/软约束和可计算性。

### 3. 执行五维匹配

运行：

```powershell
python "<skill-dir>/scripts/run_taskbook_match.py" `
  --target-dir "<target-dir>" `
  --candidate-root "<candidate-root>" `
  --profile "<taskbook_profile.json>" `
  --output-root "<result-root>"
```

默认五维有效权重为：面积35%、功能28%、拓扑23%、FOP层级9%、全局结构5%。使用连续面积可行性门控，避免功能齐全但面积相差数十倍的候选被错误推荐。

节点只在相同 `function` 内进行匈牙利一对一映射。候选额外节点允许存在；目标节点缺失必须记为未匹配并按零分处理。根节点只与根节点对应。

### 4. 排序与建筑可用性

按五维加权和得到 Top15。随后独立判断：

- `可作为重点原型`
- `条件式原型`
- `局部组织参考`
- `不建议直接原型化`

不要为了“结果好看”抬高不合格候选。面积严重失配时，保留排序和证据，但明确无强匹配。

在原 Top15 内生成 A–E 五个权值放大场景：主导维度55%，其余45%按基础权重比例分配，并继续应用面积门控。不要为 A–E 单独生成匹配数据 CSV；只在04 Word中汇总。

### 5. 生成01–05交付

严格执行 [references/delivery-contract.md](references/delivery-contract.md)。每个目标案例固定输出五个文件夹：

1. `01_Top15强匹配数据`
2. `02_Top3重点详细分析图`
3. `03_Top15综合分析图`
4. `04_A-E单项权值放大分类汇总`
5. `05_Top15带权值强分类汇总`

Top3 每个候选输出8张多角度独立PNG，并追加 `09_原始拓扑综合诊断.png`；Top15每个候选输出6张独立PNG。03根目录固定输出18张全局/证据图：旧版01–11，加上12目标CSV逻辑拓扑、13原图/原始拓扑双索引和14–18五个A–E场景综合证据页。不得以综合诊断替代多角度独立图。所有正式分析图使用3840×2160；保存每个候选的 `origin.png`、原始拓扑副本、案例信息 JSON 和统一索引。

生成图件：

```powershell
python "<skill-dir>/scripts/render_taskbook_analysis.py" `
  --result-dir "<result-root>/<目标案例名>" `
  --target-dir "<target-dir>" `
  --candidate-root "<candidate-root>"
```

04与05均为 Word。04必须引用Top15双索引与A–E五张场景证据页；05覆盖完整Top15并嵌入目标逻辑图、Top15双索引和Top3原始拓扑综合诊断，不得只写 Top3。生成 Word 时使用文档工具的渲染—检查流程；若本机缺少渲染器，如实说明结构检查与视觉渲染检查的完成状态。每个交付目录只保留一个规范文件名；文件被Word占用时停止并提示关闭，不要在结果目录创建“新版/增强版/最终版”等重复文件。

生成Word：

```powershell
python "<skill-dir>/scripts/create_taskbook_word_reports.py" `
  --result-dir "<result-root>/<目标案例名>"
```

同一批次包含两个或更多目标案例时，逐案例完成04/05后再生成批次整合报告：

```powershell
python "<skill-dir>/scripts/create_taskbook_word_reports.py" `
  --batch-root "<result-root>"
```

双案例规范文件名为 `场馆图像形状与拓扑联合匹配报告（双案例整合版）.docx`，不得并存旧版和增强版副本。

### 6. 验收

运行：

```powershell
python "<skill-dir>/scripts/validate_match_outputs.py" `
  --result-dir "<result-root>/<目标案例名>"
```

同时检查：

- 评分降序、权重和、各维贡献和综合分一致；
- Top15、Top3、origin来源和索引一致；
- PNG分辨率、长标签、图例、编号和文本不裁切；
- Top15候选原图/纯拓扑双索引完整，Top3综合诊断同时含目标逻辑图、候选原图、候选原始拓扑叠加、纯拓扑和五维解释；
- 节点编号统一规范化，保证 `0`、`0.0` 与字符串形式指向同一节点，目标逻辑图不得漏边；
- 体育场等候选集中分数接近时，图表仍能区分面积与任务书短板；
- Word表格不溢出、行不被错误拆分、重复表头有效；
- 04/05及批次整合报告使用唯一规范文件名，结果目录中没有同内容重复Word；
- 所有限制、不可计算要求和人工复核项可见。

## 旧版兼容

`scripts/run_topology_match.py`、`scripts/render_topology_paper_analysis.py` 和 `scripts/create_top10_word_report.py` 保留为旧版“外轮廓优先”兼容入口。不要在任务书驱动任务中调用它们作为最终排序流程。只有用户明确要求边界优先且轮廓语义、尺度与对象范围一致时，才读取旧版边界规则并运行。

## 交付说明

向用户报告：输出根目录、两个或多个案例的 Top1、综合分、任务书符合度、建筑原型可用性、是否存在强匹配，以及未进入评分的任务书要求。不要把综合匹配度表述为规范合规结论或最终设计决策。
