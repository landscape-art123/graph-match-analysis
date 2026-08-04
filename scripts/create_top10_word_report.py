#!/usr/bin/env python3
"""Create a publication-style Word report covering every Top 10 match case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

from result_layout import existing_layout


NAVY = "17324D"
TEAL = "1B7F79"
CORAL = "D66B57"
GOLD = "D6A84B"
PALE = "F2F6F7"
GRAY = "687682"


def set_cell_shading(cell, fill: str) -> None:
    props = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    props.append(shading)


def set_cell_margins(cell, top: int = 100, start: int = 120, bottom: int = 100, end: int = 120) -> None:
    props = cell._tc.get_or_add_tcPr()
    margins = props.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        props.append(margins)
    for side, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = margins.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row) -> None:
    props = row._tr.get_or_add_trPr()
    marker = OxmlElement("w:tblHeader")
    marker.set(qn("w:val"), "true")
    props.append(marker)


def style_run(run, size: float = 10.5, bold: bool = False, color: str = "28323C") -> None:
    run.font.name = "Microsoft YaHei"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)


def write_text(paragraph, text: str, size: float = 10.5, bold: bool = False, color: str = "28323C"):
    run = paragraph.add_run(str(text))
    style_run(run, size=size, bold=bold, color=color)
    return run


def add_heading(doc: Document, text: str, level: int) -> None:
    paragraph = doc.add_paragraph()
    paragraph.style = f"Heading {level}"
    paragraph.paragraph_format.space_before = Pt(16 if level == 1 else 10)
    paragraph.paragraph_format.space_after = Pt(7)
    write_text(paragraph, text, size=17 if level == 1 else 13, bold=True, color=NAVY)


def add_caption(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(8)
    write_text(paragraph, text, size=8.5, color=GRAY)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[float] | None = None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = False
    header = table.rows[0]
    set_repeat_table_header(header)
    for index, text in enumerate(headers):
        cell = header.cells[index]
        set_cell_shading(cell, NAVY)
        set_cell_margins(cell)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        write_text(cell.paragraphs[0], text, size=8.6, bold=True, color="FFFFFF")
        if widths:
            cell.width = Inches(widths[index])
    for row_index, values in enumerate(rows):
        cells = table.add_row().cells
        for index, value in enumerate(values):
            cell = cells[index]
            set_cell_margins(cell)
            if row_index % 2 == 1:
                set_cell_shading(cell, PALE)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            write_text(paragraph, value, size=8.2)
            if widths:
                cell.width = Inches(widths[index])
    doc.add_paragraph().paragraph_format.space_after = Pt(3)
    return table


def find_column(data: pd.DataFrame, candidates: list[str]) -> str | None:
    return next((column for column in candidates if column in data.columns), None)


def score_schema(data: pd.DataFrame) -> dict[str, str | None]:
    return {
        "rank": find_column(data, ["排名"]),
        "candidate": find_column(data, ["候选案例编号"]),
        "overall": find_column(data, ["综合相似度"]),
        "boundary": find_column(data, ["外形边界相似度"]),
        "internal": find_column(data, ["内部逻辑相似度"]),
        "direction": find_column(data, ["方向相似度"]),
        "function": find_column(data, ["功能区相似度"]),
        "topology": find_column(data, ["拓扑相似度"]),
        "depth": find_column(data, ["FOP层级相似度"]),
        "area": find_column(data, ["面积相似度"]),
        "global": find_column(data, ["全局统计相似度"]),
        "unmatched": find_column(data, ["未匹配目标节点"]),
    }


def short_id(value) -> str:
    text = str(value)
    return text[:-2] if text.endswith(".0") else text


def crop_image(source: Path, destination: Path) -> Path:
    with Image.open(source) as source_image:
        image = source_image.convert("RGB")
        # Word previews need a print-quality raster, not the multi-hundred-megapixel source plan.
        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        values = np.asarray(image)
        activity = np.any(values < 245, axis=2)
        y, x = np.where(activity)
        if len(x):
            margin = 12
            image = image.crop((max(0, x.min() - margin), max(0, y.min() - margin), min(image.width, x.max() + margin + 1), min(image.height, y.max() + margin + 1)))
        image.save(destination, format="PNG")
    return destination


def add_side_by_side_images(doc: Document, target_image: Path, candidate_image: Path, rank: int, candidate_id: str) -> None:
    table = doc.add_table(rows=2, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    labels = ("目标案例图片复核（不参与评分）", f"候选 {candidate_id} 图片复核（不参与评分）")
    for index, label in enumerate(labels):
        cell = table.cell(0, index)
        set_cell_shading(cell, PALE)
        set_cell_margins(cell)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        write_text(cell.paragraphs[0], label, size=8.5, bold=True, color=NAVY)
        picture = table.cell(1, index).paragraphs[0]
        picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
        preview = target_image if index == 0 else candidate_image
        with Image.open(preview) as preview_image:
            ratio = preview_image.width / preview_image.height
        max_width, max_height = 3.12, 1.65
        width = min(max_width, max_height * ratio)
        height = width / ratio
        picture.add_run().add_picture(str(preview), width=Inches(width), height=Inches(height))
    add_caption(doc, f"图 {rank:02d}  目标与候选 {candidate_id} 的平面图片复核。图片不参与拓扑评分。")


def add_existing_figure(doc: Document, figure: Path, caption: str, width: float = 6.5) -> None:
    if not figure.is_file():
        return
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(figure), width=Inches(width))
    add_caption(doc, caption)


def candidate_assessment(row: pd.Series, schema: dict[str, str | None]) -> str:
    scores = {name: float(row[column]) for name, column in schema.items() if name in {"boundary", "internal", "direction", "function", "topology", "depth", "area", "global"} and column and pd.notna(row[column])}
    if not scores:
        return "评分明细缺失，无法自动形成分项结论。"
    strongest = max(scores, key=scores.get)
    weakest = min(scores, key=scores.get)
    labels = {"boundary": "外形边界", "internal": "内部逻辑", "direction": "方向", "function": "功能覆盖", "topology": "拓扑结构", "depth": "FOP层级", "area": "面积", "global": "全局统计"}
    return f"该候选在{labels[strongest]}维度表现最强（{scores[strongest]:.3f}），主要限制来自{labels[weakest]}（{scores[weakest]:.3f}）。应结合完整节点映射和数据质量记录进行人工复核。"


def quality_summary(quality: dict[str, object] | None) -> str:
    if not quality:
        return "未记录额外清洗问题"

    def value(key: str, default: object = 0) -> object:
        return quality.get(key, default)

    node_text = f"节点 {value('raw_node_count', '—')} -> {value('usable_node_count', '—')}"
    edge_text = f"边 {value('raw_edge_count', '—')} -> {value('usable_edge_count', '—')}"
    removed = {
        "F 节点": value("dropped_f_nodes"),
        "无效节点": value("dropped_invalid_nodes"),
        "无效边": value("dropped_invalid_edges"),
        "自环": value("dropped_self_loops"),
        "重复边": value("dropped_duplicate_edges"),
        "异常权重边": value("dropped_bad_weight_semantics"),
    }
    removal_text = "、".join(f"{label}{count}" for label, count in removed.items() if isinstance(count, (int, float)) and count) or "无"
    structure_text = f"FOP 边 {value('fop_edge_count', '—')}，局部边 {value('local_edge_count', '—')}，不可达节点 {value('unreachable_non_fop_nodes', '—')}"
    return f"{node_text}；{edge_text}；清洗剔除：{removal_text}；{structure_text}"


def set_document_style(document: Document) -> None:
    section = document.sections[0]
    section.top_margin = Cm(1.65)
    section.bottom_margin = Cm(1.65)
    section.left_margin = Cm(1.7)
    section.right_margin = Cm(1.7)
    normal = document.styles["Normal"]
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.22
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    write_text(footer, "场馆拓扑相似度匹配 | Top 10 深度分析报告", size=8.5, color=GRAY)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 Top 10 场馆拓扑匹配 Word 深度分析报告")
    parser.add_argument("--result-dir", "--output-dir", dest="result_dir", type=Path, required=True, help="目标案例结果目录")
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="默认写入 04_分析报告/Top10_匹配深度分析报告.docx")
    args = parser.parse_args()

    layout = existing_layout(args.result_dir)
    data = pd.read_csv(layout.match_data / "top10_results.csv", encoding="utf-8-sig")
    schema = score_schema(data)
    required = ("rank", "candidate", "overall", "boundary", "internal", "direction", "function", "topology", "depth", "area", "global", "unmatched")
    missing = [name for name in required if not schema[name]]
    if missing:
        raise ValueError(f"top10_results.csv 缺少严格拓扑匹配字段: {', '.join(missing)}")
    details = json.loads((layout.match_data / "full_match_details.json").read_text(encoding="utf-8"))
    record_by_id = {str(item.get("candidate_id")): item for item in details.get("results", [])}
    assets = layout.word_assets
    assets.mkdir(parents=True, exist_ok=True)
    target_crop = crop_image(args.target_dir / "origin.png", assets / "target_图片复核.png")

    document = Document()
    set_document_style(document)
    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(75)
    write_text(title, "场馆拓扑相似度匹配", size=27, bold=True, color=NAVY)
    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    write_text(subtitle, "Top 10 全案例深度分析报告", size=18, bold=True, color=TEAL)
    document.add_paragraph()
    metadata = add_table(document, ["项目", "内容"], [
        ["目标案例", str(args.target_dir.name)],
        ["候选库", str(args.candidate_root)],
        ["Top 10 输出", "外形边界、内部逻辑、全量节点映射与拓扑证据"],
        ["评分原则", "外形边界优先；内部部分图匹配；严格优先级排序"],
    ], [1.45, 5.0])
    document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    add_heading(document, "执行摘要", 1)
    first = data.sort_values(schema["rank"]).iloc[0]
    write_text(document.add_paragraph(), f"本报告覆盖严格优先级排序的前 10 个候选。排名第 1 的候选为 {short_id(first[schema['candidate']])}，综合相似度为 {float(first[schema['overall']]):.3f}。完整分项、映射与数据质量信息均来自同目录中的 CSV 和 JSON 明细。")
    overview_rows = []
    metric_keys = ["overall", "boundary", "internal", "direction", "function", "topology", "depth", "area", "global"]
    metric_labels = ["综合", "外形边界", "内部逻辑", "方向", "功能", "拓扑", "层级", "面积", "全局"]
    for _, row in data.sort_values(schema["rank"]).iterrows():
        values = [f"{float(row[schema[key]]):.3f}" if schema[key] and pd.notna(row[schema[key]]) else "不可用" for key in metric_keys]
        overview_rows.append([str(int(row[schema["rank"]])), short_id(row[schema["candidate"]]), *values])
    add_table(document, ["排名", "候选", *metric_labels], overview_rows, [0.35, 0.48, 0.50, 0.68, 0.68, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46])
    for pattern, caption in (("匹配结果摘要图.png", "图 1  外形优先的匹配摘要与首位候选证据。"), ("全量候选_外形-内部一致性散点图.png", "图 2  全量候选的外形与内部双证据关系。"), ("外形边界_Top20对比图.png", "图 3  目标外形与 Top20 候选边界对比。"), ("Top20_结构指纹分解图.png", "图 4  Top20 的多层结构指纹分解。"), ("前10名_外形与内部评分分解.png", "图 5  前 10 名候选的外形与内部评分分解。"), ("Top20_外形与内部排序对照.png", "图 6  外形、内部和最终排序的证据对照。")):
        figures = list(layout.figures.glob(pattern))
        if figures:
            add_existing_figure(document, figures[0], caption)

    add_heading(document, "方法、参数与数据质量", 1)
    write_text(document.add_paragraph(), "首先提取最大外部轮廓，采用掩膜配准、轮廓、径向签名与几何描述子形成外形边界首要证据；颜色、文字与内部填色不参与该分数。随后仅在同功能区节点组内使用匈牙利算法建立一对一内部映射，并比较方向、FOP邻接、局部边、层级、面积与全局结构。候选额外节点不强行匹配；测试节点缺失记录为未匹配。")
    method = details.get("method", {})
    method_rows = [[str(key), json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)] for key, value in method.items()]
    if method_rows:
        add_table(document, ["参数", "取值"], method_rows, [2.0, 4.45])
    quality = details.get("target_quality", {})
    write_text(document.add_paragraph(), f"目标数据质量：{quality_summary(quality)}。跳过候选数量：{len(details.get('skipped_entries', []))}。")

    for case_number, (_, row) in enumerate(data.sort_values(schema["rank"]).iterrows(), 1):
        document.add_section(WD_SECTION_START.NEW_PAGE)
        rank = int(row[schema["rank"]])
        candidate_id = short_id(row[schema["candidate"]])
        record = record_by_id.get(candidate_id, {})
        add_heading(document, f"案例 {case_number:02d} | 排名 {rank:02d} | 候选 {candidate_id}", 1)
        write_text(document.add_paragraph(), candidate_assessment(row, schema))
        score_rows = []
        for label, key in zip(metric_labels, metric_keys):
            column = schema[key]
            score_rows.append([label, f"{float(row[column]):.4f}" if column and pd.notna(row[column]) else "不可用"])
        score_rows.extend([
            ["未匹配目标节点", str(row[schema["unmatched"]]) if schema["unmatched"] else str(record.get("unmatched_test_nodes", "未提供"))],
            ["候选额外节点", str(record.get("candidate_extra_nodes", "未提供"))],
            ["候选数据质量", quality_summary(record.get("candidate_quality"))],
        ])
        add_table(document, ["指标", "数值/状态"], score_rows, [2.2, 4.25])
        candidate_crop = crop_image(args.candidate_root / candidate_id / "origin.png", assets / f"rank_{rank:02d}_candidate_{candidate_id}_图片复核.png")
        add_side_by_side_images(document, target_crop, candidate_crop, rank, candidate_id)

        visual_dir = layout.top3_visuals
        composite = visual_dir / f"rank_{rank:02d}_candidate_{candidate_id}_综合对照.png"
        boundary_image = visual_dir / f"rank_{rank:02d}_candidate_{candidate_id}_外形边界对比.png"
        internal_image = visual_dir / f"rank_{rank:02d}_candidate_{candidate_id}_内部逻辑对比.png"
        mapping_image = visual_dir / f"rank_{rank:02d}_candidate_{candidate_id}_节点映射.png"
        add_existing_figure(document, composite, f"图 {rank:02d}-A  候选 {candidate_id} 的综合对照。")
        add_existing_figure(document, boundary_image, f"图 {rank:02d}-B  候选 {candidate_id} 的外形边界专项证据。")
        add_existing_figure(document, internal_image, f"图 {rank:02d}-C  候选 {candidate_id} 的内部逻辑专项证据。")
        add_existing_figure(document, mapping_image, f"图 {rank:02d}-D  候选 {candidate_id} 的节点映射与拓扑关系。")

        topology = record.get("topology_details", {})
        if topology:
            add_table(document, ["拓扑内部指标", "得分"], [[str(key), f"{float(value):.4f}" if isinstance(value, (int, float)) else str(value)] for key, value in topology.items()], [2.4, 4.05])
        mapping_rows = []
        for item in record.get("node_mapping_records", []):
            mapping_rows.append([
                str(item.get("test_node_id", "")), str(item.get("candidate_node_id", "")), str(item.get("function", "")),
                f"{float(item.get('node_score', 0)):.3f}", f"{float(item.get('direction', 0)):.3f}" if isinstance(item.get("direction"), (int, float)) else "不可用",
                f"{float(item.get('fop_adjacency', 0)):.3f}", f"{float(item.get('depth', 0)):.3f}", f"{float(item.get('area', 0)):.3f}",
            ])
        add_heading(document, "节点映射与分项证据", 2)
        if mapping_rows:
            add_table(document, ["目标节点", "候选节点", "功能", "节点分", "方向", "FOP邻接", "层级", "面积"], mapping_rows, [0.62, 0.62, 1.32, 0.56, 0.52, 0.72, 0.52, 0.52])
        else:
            write_text(document.add_paragraph(), "该候选缺少可用的节点映射明细。")
        if record.get("unmatched_test_nodes"):
            write_text(document.add_paragraph(), f"未匹配目标节点：{record['unmatched_test_nodes']}", color=CORAL)

    add_heading(document, "结论与使用边界", 1)
    write_text(document.add_paragraph(), "本报告中的排名表示功能组织、拓扑关系和面积等属性的可解释相似度，不等同于建筑方案在运行效率、造价、容量或体验上的确定等价。应结合图件复核、原始数据质量以及业务语境使用 Top 10 结果。")
    out_path = args.out or layout.reports / "Top10_匹配深度分析报告.docx"
    document.save(out_path)
    print(f"[完成] Word 报告已生成: {out_path}")


if __name__ == "__main__":
    main()
