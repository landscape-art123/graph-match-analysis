from __future__ import annotations

import argparse
import json
import math
from datetime import date
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


NAVY = "17324D"
TEAL = "167D78"
CORAL = "C65D4A"
GOLD = "C99A35"
BLUE = "4A7FA7"
INK = "26333B"
MUTED = "66757F"
GRID = "D8E0E4"
PALE = "F2F4F7"
LIGHT_TEAL = "E4F1EE"
LIGHT_CORAL = "F6E7E3"
WHITE = "FFFFFF"
DIMS = ["area", "function", "topology", "depth", "global"]
DIM_LABELS = {"area": "面积规模", "function": "功能构成", "topology": "拓扑关系", "depth": "FOP层级", "global": "全局结构"}
LETTERS = {"A": "面积主导", "B": "功能主导", "C": "拓扑主导", "D": "FOP层级主导", "E": "全局结构主导"}


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def set_run(run, size: float = 11, bold: bool = False, color: str = INK, italic: bool = False) -> None:
    run.font.name = "Calibri"
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), "Calibri")
    rfonts.set(qn("w:hAnsi"), "Calibri")
    rfonts.set(qn("w:eastAsia"), "微软雅黑")
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = rgb(color)


def set_cell_shading(cell, fill: str) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    shd = tcpr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tcpr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top: int = 80, start: int = 120, bottom: int = 80, end: int = 120) -> None:
    tc = cell._tc
    tcpr = tc.get_or_add_tcPr()
    tcmar = tcpr.first_child_found_in("w:tcMar")
    if tcmar is None:
        tcmar = OxmlElement("w:tcMar")
        tcpr.append(tcmar)
    for tag, value in [("top", top), ("start", start), ("bottom", bottom), ("end", end)]:
        node = tcmar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            tcmar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths_in: list[float]) -> None:
    widths = [round(value * 1440) for value in widths_in]
    delta = 9360 - sum(widths)
    widths[-1] += delta
    table.autofit = False
    tblpr = table._tbl.tblPr
    tblw = tblpr.find(qn("w:tblW"))
    if tblw is None:
        tblw = OxmlElement("w:tblW")
        tblpr.append(tblw)
    tblw.set(qn("w:w"), "9360")
    tblw.set(qn("w:type"), "dxa")
    tblind = tblpr.find(qn("w:tblInd"))
    if tblind is None:
        tblind = OxmlElement("w:tblInd")
        tblpr.append(tblind)
    tblind.set(qn("w:w"), "120")
    tblind.set(qn("w:type"), "dxa")
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)
    for row in table.rows:
        trpr = row._tr.get_or_add_trPr()
        if trpr.find(qn("w:cantSplit")) is None:
            trpr.append(OxmlElement("w:cantSplit"))
        for cell, width in zip(row.cells, widths):
            tcpr = cell._tc.get_or_add_tcPr()
            tcw = tcpr.find(qn("w:tcW"))
            if tcw is None:
                tcw = OxmlElement("w:tcW")
                tcpr.append(tcw)
            tcw.set(qn("w:w"), str(width))
            tcw.set(qn("w:type"), "dxa")
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def repeat_header(row) -> None:
    trpr = row._tr.get_or_add_trPr()
    header = trpr.find(qn("w:tblHeader"))
    if header is None:
        header = OxmlElement("w:tblHeader")
        header.set(qn("w:val"), "true")
        trpr.append(header)


def add_table(doc: Document, headers: list[str], rows: list[list[Any]], widths: list[float], font_size: float = 8.6) -> Any:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for index, value in enumerate(headers):
        cell = table.rows[0].cells[index]
        set_cell_shading(cell, NAVY)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(str(value))
        set_run(run, font_size, True, WHITE)
    repeat_header(table.rows[0])
    for ri, values in enumerate(rows, 1):
        cells = table.add_row().cells
        for ci, value in enumerate(values):
            if ri % 2 == 0:
                set_cell_shading(cells[ci], PALE)
            p = cells[ci].paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == len(values) - 1 and len(str(value)) > 12 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(value))
            set_run(run, font_size, False, INK)
    set_table_geometry(table, widths)
    after = doc.add_paragraph()
    after.paragraph_format.space_after = Pt(3)
    return table


def add_text(doc: Document, text: str, size: float = 11, bold: bool = False, color: str = INK, align: int = WD_ALIGN_PARAGRAPH.LEFT, before: float = 0, after: float = 6, italic: bool = False, keep: bool = False) -> Any:
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.10
    p.paragraph_format.keep_with_next = keep
    run = p.add_run(text)
    set_run(run, size, bold, color, italic)
    return p


def add_heading(doc: Document, text: str, level: int = 1) -> Any:
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    return p


def add_callout(doc: Document, label: str, text: str, fill: str = LIGHT_TEAL, accent: str = TEAL) -> None:
    table = doc.add_table(rows=1, cols=1)
    cell = table.cell(0, 0)
    set_cell_shading(cell, fill)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(label + "  ")
    set_run(run, 10.5, True, accent)
    run = p.add_run(text)
    set_run(run, 10.5, False, INK)
    set_table_geometry(table, [6.5])
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_image(doc: Document, path: Path, caption: str, width: float = 6.28) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Word待嵌入图不存在：{path}")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    shape = p.add_run().add_picture(str(path), width=Inches(width))
    shape._inline.docPr.set("descr", path.stem)
    shape._inline.docPr.set("title", path.stem)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(0)
    cap.paragraph_format.space_after = Pt(7)
    run = cap.add_run(caption)
    set_run(run, 8.5, False, MUTED, True)


def page_break(doc: Document) -> None:
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def save_document(doc: Document, output: Path) -> None:
    """Atomically write the canonical report without creating adjacent variants."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.building.docx")
    doc.save(temporary)
    try:
        temporary.replace(output)
    except PermissionError as exc:
        temporary.unlink(missing_ok=True)
        raise PermissionError(f"规范文件正在被Word或预览器占用，请关闭后重试；未创建第二份报告：{output}") from exc


def add_page_field(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("场馆任务书驱动匹配 | 第 ")
    set_run(run, 8.5, False, MUTED)
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr)
    run._r.append(fld_char2)


def configure_document(doc: Document, case_name: str, report_type: str) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    normal.font.size = Pt(11)
    normal.font.color.rgb = rgb(INK)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10
    settings = {
        "Heading 1": (16, NAVY, 16, 8),
        "Heading 2": (13, BLUE, 12, 6),
        "Heading 3": (12, NAVY, 8, 4),
    }
    for name, (size, color, before, after) in settings.items():
        style = styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = rgb(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
    header = section.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    hp.paragraph_format.space_after = Pt(0)
    run = hp.add_run(f"{report_type}  |  {case_name}")
    set_run(run, 8.5, False, MUTED)
    add_page_field(section.footer.paragraphs[0])


def cover(doc: Document, kicker: str, title: str, subtitle: str, case_name: str, profile: dict[str, Any], candidate_root: str) -> None:
    project = profile.get("project", {})
    gross_area = project.get("gross_area_m2")
    seats = project.get("seats")
    scale_parts = [f"{gross_area:,.0f}㎡" if isinstance(gross_area, (int, float)) else "总建面未量化"]
    scale_parts.append(f"{seats:,.0f}座" if isinstance(seats, (int, float)) else "座席未量化")
    scale_parts.append(str(project.get("storeys") or "层数未量化"))
    add_text(doc, kicker, 10.5, True, GOLD, WD_ALIGN_PARAGRAPH.LEFT, before=16, after=8)
    add_text(doc, title, 26, True, NAVY, WD_ALIGN_PARAGRAPH.LEFT, after=5)
    add_text(doc, subtitle, 13.5, False, BLUE, WD_ALIGN_PARAGRAPH.LEFT, after=18)
    metadata = [
        ["目标案例", case_name],
        ["任务书对象", f"{project.get('project_type', '未注明')} | {project.get('target_scope', '未注明')}"],
        ["任务书规模", " | ".join(scale_parts)],
        ["候选库", candidate_root],
        ["生成日期", date.today().isoformat()],
    ]
    add_table(doc, ["字段", "内容"], metadata, [1.25, 5.25], 9.0)
    add_text(doc, "本轮正式评分 = 目标CSV优先 + 任务书功能/关系/流线增强；origin.png仅人工复核", 11, True, CORAL, WD_ALIGN_PARAGRAPH.LEFT, before=14, after=10)
    semantics = profile.get("semantics", {})
    add_callout(doc, "语义修正", f"目标根节点={semantics.get('target_root_semantics', '未注明')}；候选根节点={semantics.get('candidate_root_semantics', '未注明')}；根节点面积比较={'启用' if semantics.get('compare_root_area') else '关闭'}。根节点用于关键联系拓扑，面积默认比较非FOP功能。", LIGHT_CORAL, CORAL)
    page_break(doc)


def score_color(value: float) -> str:
    if value >= 0.70:
        return TEAL
    if value >= 0.50:
        return GOLD
    return CORAL


def load_case(case_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, float]]:
    payload = json.loads((case_dir / "01_Top15强匹配数据" / "匹配结果与任务书证据.json").read_text(encoding="utf-8"))
    return payload["profile"], payload["top15"], payload["scenarios"], payload["weights"]


def create_ae(case_dir: Path, profile: dict[str, Any], results: list[dict[str, Any]], scenarios: dict[str, Any], weights: dict[str, float]) -> Path:
    out = case_dir / "04_A-E单项权值放大分类汇总" / "04_A-E单项权值放大分类汇总.docx"
    doc = Document()
    configure_document(doc, case_dir.name, "A-E单项权值场景")
    cover(doc, "设计决策场景", "A-E 单项权值放大分类汇总", "在原Top15内回答五种不同建筑设计问题", case_dir.name, profile, profile.get("candidate_root", "见01目标基准JSON"))
    add_heading(doc, "1  分类逻辑", 1)
    add_callout(doc, "重要说明", "A-E 是五种权值主导场景，不是优劣等级。每类把主导维度放大到55%，其余四维按基础有效权重比例分配45%，并保留面积可行性门控。")
    rows = []
    for letter, scenario in scenarios.items():
        focus = scenario["focus"]
        weights_text = "；".join(f"{DIM_LABELS[k]} {scenario['weights'][k]:.1%}" for k in DIMS)
        purpose = {
            "A": "优先寻找规模和功能面积可迁移的原型",
            "B": "优先寻找任务书功能配置完整的原型",
            "C": "优先寻找FOP外围关键关系可借鉴的原型",
            "D": "优先寻找进退场短捷、层级清晰的原型",
            "E": "优先寻找运营支撑和整体结构完整的原型",
        }[letter]
        rows.append([letter, LETTERS[letter], weights_text, purpose])
    add_table(doc, ["类别", "主导场景", "完整权重", "建筑师使用方式"], rows, [0.55, 1.25, 2.75, 1.95], 7.7)
    add_heading(doc, "2  基础强排序与场景关系", 1)
    top = results[0]
    add_text(doc, f"原始任务书驱动强排序第1名为案例 {top['candidate_id']}，综合匹配度 {top['overall']:.3f}，任务书符合度 {top['taskbook_score']:.3f}。A-E只在这15个候选内部换权重重排，不反向修改01/03/05中的强排序。")
    add_image(doc, case_dir / "03_Top15综合分析图" / "11_Top15_origin及案例名称统一索引.png", "Top15候选原图统一索引：确认排名、案例名称和origin.png。", 6.1)
    page_break(doc)
    add_image(doc, case_dir / "03_Top15综合分析图" / "13_Top15原图与原始拓扑双索引.png", "Top15原图—原始拓扑双索引：候选平面与纯拓扑同屏回查。", 6.1)
    page_break(doc)
    add_heading(doc, "3  A-E 名次矩阵", 1)
    matrix_rows = []
    for result in results:
        values = []
        for letter in scenarios:
            item = next(item for item in scenarios[letter]["items"] if item["candidate_id"] == result["candidate_id"])
            values.append(item["rank"])
        matrix_rows.append([result["rank"], result["candidate_id"], *values, result["feasibility"]])
    add_table(doc, ["强排", "案例", "A", "B", "C", "D", "E", "原型可用性"], matrix_rows, [0.55, 0.80, 0.55, 0.55, 0.55, 0.55, 0.55, 2.40], 8.1)
    add_text(doc, "读法：同一候选在A-E中的名次变化越大，说明它具有鲜明的单项优势或短板；名次稳定则表示五维更均衡。", 9.5, False, MUTED)
    page_break(doc)
    for scene_no, letter in enumerate(scenarios, 14):
        scenario = scenarios[letter]
        page_break(doc)
        add_heading(doc, f"{letter}  {LETTERS[letter]}", 1)
        purpose = {
            "A": "适用于控制总量、单体尺度和主要功能面积最优先的方案阶段。",
            "B": "适用于先建立任务书功能清单与功能数量完整性的方案阶段。",
            "C": "适用于研究竞赛核心层、FOP缓冲和赛事运行组织的方案阶段。",
            "D": "适用于研究运动员、裁判、媒体、VIP短捷到场与分流的方案阶段。",
            "E": "适用于研究观众服务、安保、交通、商业、辅助和运营整体性的方案阶段。",
        }[letter]
        add_text(doc, purpose, 10.5, True, BLUE)
        top5 = scenario["items"][:5]
        rows = []
        for item in top5:
            result = next(r for r in results if r["candidate_id"] == item["candidate_id"])
            rows.append([item["rank"], item["candidate_id"], f"{item['score']:.3f}", f"{result['enhanced'][scenario['focus']]:.3f}", result["feasibility"], f"面积倍率 {result['area']['ratio']:.2f}x"])
        add_table(doc, ["场景排名", "案例", "场景分", "主导维度分", "原型可用性", "关键限制"], rows, [0.75, 0.70, 0.75, 0.95, 1.35, 2.00], 8.1)
        add_image(doc, case_dir / "03_Top15综合分析图" / f"{scene_no:02d}_{letter}场景Top3原图与原始拓扑综合对照.png", f"{letter}场景Top3：origin、原始平面拓扑叠加、纯拓扑及场景/基准分同屏证据。", 6.1)
    add_heading(doc, "4  使用边界", 1)
    add_callout(doc, "建筑设计提醒", "A-E高排名不等于可直接套用。建筑师应回到02/03中的独立PNG，核验面积、任务书功能、关键关系、流线、origin原图以及未匹配节点，再决定借鉴范围。", LIGHT_CORAL, CORAL)
    site_status = profile.get("project", {}).get("site_outline_status", "未说明")
    add_text(doc, f"任务书场地轮廓状态：{site_status}。只有存在同语义、可计算总平/场地轮廓时才可新增场地形状、入口方位、退界和室外集散匹配；不得以候选origin.png替代目标场地。")
    save_document(doc, out)
    return out


def candidate_summary(doc: Document, result: dict[str, Any], profile: dict[str, Any], case_dir: Path, detailed: bool) -> None:
    add_heading(doc, f"案例 {result['rank']:02d} | {result['candidate_id']} | {result['strong_class']}", 1)
    add_text(doc, f"任务书驱动综合匹配度 {result['overall']:.3f}；任务书符合度 {result['taskbook_score']:.3f}；原型可用性：{result['feasibility']}。", 11, True, score_color(result["overall"]))
    score_rows = []
    for key in DIMS:
        score_rows.append([DIM_LABELS[key], f"{result['enhanced'][key]:.3f}", f"{result['contributions'][key]:.3f}"])
    add_table(doc, ["维度", "任务书增强分", "加权贡献"], score_rows, [2.20, 2.10, 2.20], 8.4)
    add_text(doc, f"面积证据：候选/目标非FOP相关功能面积 {result['area']['ratio']:.2f}x，面积分 {result['area']['score']:.3f}，面积门控 {result['area_gate']:.3f}。功能满足 {result['req_score']:.1%}，关键关系 {result['relation_score']:.1%}，流线代理 {result['circulation_score']:.1%}。", 9.8)
    if detailed:
        folder = case_dir / "02_Top3重点详细分析图" / f"Rank{result['rank']:02d}_案例{result['candidate_id']}"
        add_image(doc, folder / "09_原始拓扑综合诊断.png", f"图：案例 {result['candidate_id']} 的目标逻辑拓扑、候选原图、原始拓扑、五维评分与设计迁移综合诊断", 6.1)
        add_image(doc, folder / "06_任务书合规矩阵.png", f"图：案例 {result['candidate_id']} 的任务书合规雷达", 5.8)
        add_image(doc, folder / "08_综合结论.png", f"图：案例 {result['candidate_id']} 的建筑设计迁移结论", 5.8)
    else:
        if result["area"]["score"] < 0.25:
            add_callout(doc, "面积风险", "该候选面积差异过大，只能研究功能关系和局部组织，不能作为尺度原型。", LIGHT_CORAL, CORAL)
        elif result["relation_score"] < 0.60:
            add_callout(doc, "关系风险", "核心功能与FOP缓冲根节点的联系不足，需要重构竞赛核心层组织。", LIGHT_CORAL, CORAL)
        else:
            add_callout(doc, "建议", "可进入下一轮平面图、看台、疏散和专项系统人工复核。", LIGHT_TEAL, TEAL)


def create_strong(case_dir: Path, profile: dict[str, Any], results: list[dict[str, Any]], scenarios: dict[str, Any], weights: dict[str, float]) -> Path:
    out = case_dir / "05_Top15带权值强分类汇总" / "05_Top15带权值强分类汇总.docx"
    doc = Document()
    configure_document(doc, case_dir.name, "Top15任务书驱动强匹配")
    cover(doc, "建筑案例筛选报告", "Top15 带权值强匹配分类汇总", "从任务书要求到可迁移建筑原型的可解释证据链", case_dir.name, profile, profile.get("candidate_root", "见01目标基准JSON"))
    top = results[0]
    add_heading(doc, "1  执行摘要", 1)
    add_text(doc, f"强排序第1名为案例 {top['candidate_id']}，任务书驱动综合匹配度 {top['overall']:.3f}，任务书符合度 {top['taskbook_score']:.3f}，分类为“{top['strong_class']}”，原型可用性为“{top['feasibility']}”。", 12, True, NAVY)
    if all(r["feasibility"] == "不建议直接原型化" for r in results):
        add_callout(doc, "无强原型结论", "Top15是按得分高低输出的相对排序，但没有候选达到可直接原型化条件。建筑师只能借鉴功能/拓扑片段，不能直接套用面积和总体方案。", LIGHT_CORAL, CORAL)
    else:
        add_callout(doc, "筛选结论", "Top15是无门槛相对强排序；“局部组织参考”及以下均需二次设计，不等于合格方案。", LIGHT_TEAL, TEAL)
    add_image(doc, case_dir / "03_Top15综合分析图" / "01_Top15任务书驱动强匹配排序.png", "图1  Top15任务书驱动强排序", 6.1)
    page_break(doc)
    add_heading(doc, "2  任务书设计画像", 1)
    project = profile.get("project", {})
    facts = [
        ["项目类型", project.get("project_type", "未注明")],
        ["匹配范围", project.get("target_scope", "未注明")],
        ["规模", f"总建面 {project.get('gross_area_m2', '未量化')}㎡；座席 {project.get('seats', '未量化')}；{project.get('storeys', '层数未量化')}"] ,
        ["场地轮廓", project.get("site_outline_status", "未说明")],
    ]
    add_table(doc, ["设计控制项", "任务书解读"], facts, [1.45, 5.05], 8.9)
    req_rows = [[
        item.get("category", ""), item.get("requirement", ""), item.get("constraint", ""),
        item.get("scoring_note") or item.get("computability", ""),
    ] for item in profile.get("requirements_evidence", [])]
    add_table(doc, ["类别", "任务书要求", "约束", "本轮处理"], req_rows, [0.85, 2.70, 0.75, 2.20], 7.4)
    add_image(doc, case_dir / "03_Top15综合分析图" / "12_目标CSV逻辑拓扑图.png", "目标CSV逻辑拓扑：仅表达节点—边关系，不代表场地轮廓或平面坐标。", 6.1)
    page_break(doc)
    add_heading(doc, "3  方法、权重与语义修正", 1)
    add_text(doc, "匹配以目标nodes_good.csv和edges_good.csv为几何/功能关系基线，再将任务书的必需功能、数量、关键联系、流线短捷和运营支撑嵌入五个维度。任务书中候选CSV无法证明的总建面、座席、总图、消防和专项系统不会伪造成算法得分。")
    semantics = profile.get("semantics", {})
    root_area_text = (
        "目标与候选根节点语义一致，允许根节点面积作为面积证据的一部分"
        if semantics.get("compare_root_area")
        else "目标与候选根节点语义不一致或未确认，剔除根节点面积"
    )
    method_rows = [
        ["面积规模", f"{weights['area']:.0%}", f"{root_area_text}；比较非FOP同功能面积、相关总量和功能配比，并施加连续面积门控"],
        ["功能构成", f"{weights['function']:.0%}", "CSV功能覆盖60% + 任务书必需功能/数量40%"],
        ["拓扑关系", f"{weights['topology']:.0%}", "CSV拓扑55% + 任务书关键功能与缓冲根节点关系45%"],
        ["FOP层级", f"{weights['depth']:.0%}", "CSV层级60% + 任务书到场短捷/分流代理40%"],
        ["全局结构", f"{weights['global']:.0%}", "CSV整体结构60% + 运营完整度40%"],
    ]
    add_table(doc, ["维度", "权重", "计算与建筑含义"], method_rows, [1.10, 0.80, 4.60], 8.2)
    if semantics.get("target_csv_scope_matches_taskbook_gfa"):
        area_note = "任务书总建面与目标CSV范围已确认一致；仍保持CSV原单位，不从图片估算或自动缩放。"
    else:
        area_note = "任务书总建面与目标局部CSV范围不一致或未确认；不自动猜测单位或缩放，以原CSV单位比较候选，并把冲突写入01审计表。"
    add_callout(doc, "面积口径", area_note, LIGHT_CORAL, CORAL)
    page_break(doc)
    add_heading(doc, "4  Top15 强匹配总表", 1)
    table_rows = []
    for r in results:
        table_rows.append([r["rank"], r["candidate_id"], f"{r['overall']:.3f}", f"{r['taskbook_score']:.3f}", r["strong_class"], f"{r['area']['ratio']:.2f}x", r["feasibility"]])
    add_table(doc, ["排名", "案例", "综合", "任务书", "强分类", "面积倍率", "原型可用性"], table_rows, [0.50, 0.70, 0.65, 0.70, 1.45, 0.80, 1.70], 7.7)
    add_image(doc, case_dir / "03_Top15综合分析图" / "02_Top15任务书合规热图.png", "图2  Top15任务书合规证据", 6.1)
    page_break(doc)
    add_image(doc, case_dir / "03_Top15综合分析图" / "11_Top15_origin及案例名称统一索引.png", "Top15候选origin.png统一索引。", 6.1)
    page_break(doc)
    add_image(doc, case_dir / "03_Top15综合分析图" / "13_Top15原图与原始拓扑双索引.png", "Top15候选原图与原始拓扑双索引：平面分区、案例编号和节点—边结构同屏复核。", 6.1)
    page_break(doc)
    add_heading(doc, "5  Top3 重点候选", 1)
    add_text(doc, "以下三项为重点深度复核对象。每个案例在02文件夹中有8张多角度独立PNG，并新增第9张原始拓扑综合诊断，整合目标CSV逻辑图、候选原图、平面拓扑叠加、纯拓扑、五维评分和设计迁移优先级。", 10.5, True, BLUE)
    for index, result in enumerate(results[:3]):
        if index > 0:
            page_break(doc)
        candidate_summary(doc, result, profile, case_dir, True)
    page_break(doc)
    add_heading(doc, "6  Top4-Top15 逐项摘要", 1)
    for idx, result in enumerate(results[3:], 3):
        candidate_summary(doc, result, profile, case_dir, False)
        if idx < len(results) - 1 and (idx - 3) % 2 == 1:
            page_break(doc)
    page_break(doc)
    add_heading(doc, "7  建筑师使用边界与下一轮", 1)
    add_callout(doc, "可直接使用", "01中的CSV用于复算；02中的Top3独立PNG用于重点研究；03中的全局和逐案例PNG用于多角度筛选；origin.png用于人工复核平面组织。", LIGHT_TEAL, TEAL)
    add_callout(doc, "不可直接使用", "不得把综合分等同于设计合规；不得用候选origin的颜色、文字或填色替代面积、场地和规范审查；不得把候选缓冲根节点面积与目标竞赛场地面积直接比较。", LIGHT_CORAL, CORAL)
    add_text(doc, "下一轮如补充可计算总平、场地红线或任务书附图，应新增场地轮廓、主要入口、退界、室外集散、道路方位和室内外联系等维度，并在保持本轮结果可复算的前提下重新排序。")
    save_document(doc, out)
    return out


def discover_case_dirs(batch_root: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in batch_root.iterdir()
            if path.is_dir() and (path / "01_Top15强匹配数据" / "匹配结果与任务书证据.json").is_file()
        ),
        key=lambda path: path.name,
    )


def create_integrated(batch_root: Path, case_dirs: list[Path]) -> Path:
    if len(case_dirs) < 2:
        raise ValueError("整合报告至少需要两个已完成01–05结构的目标案例")
    suffix = "双案例整合版" if len(case_dirs) == 2 else "多案例整合版"
    out = batch_root / f"场馆图像形状与拓扑联合匹配报告（{suffix}）.docx"
    doc = Document()
    configure_document(doc, " / ".join(path.name for path in case_dirs), "场馆图像形状与拓扑联合匹配")
    add_text(doc, "建筑案例筛选总报告", 10.5, True, GOLD, before=16, after=8)
    add_text(doc, "场馆图像形状与拓扑联合匹配报告", 25, True, NAVY, after=5)
    add_text(doc, f"{suffix}｜任务书、目标CSV、候选原图与原始拓扑联合证据", 13, False, BLUE, after=16)
    add_callout(doc, "证据优先级", "任务书硬约束与目标CSV实值优先；候选原始拓扑用于人工核验；origin.png及其颜色、文字、材质和内部填色不参与正式评分。")
    add_callout(doc, "原型门槛", "Top15始终按五维加权和排序，但允许全部候选均不具备直接原型化条件。面积严重失配时必须保留“无强匹配”结论。", LIGHT_CORAL, CORAL)
    summary_rows = []
    loaded: list[tuple[Path, dict[str, Any], list[dict[str, Any]]]] = []
    for case_dir in case_dirs:
        profile, results, _, _ = load_case(case_dir)
        loaded.append((case_dir, profile, results))
        top = results[0]
        summary_rows.append([case_dir.name, top["candidate_id"], f"{top['overall']:.3f}", f"{top['taskbook_score']:.3f}", f"{top['area']['ratio']:.2f}x", top["feasibility"]])
    add_table(doc, ["目标案例", "Top1", "综合", "任务书", "面积倍率", "原型可用性"], summary_rows, [1.45, 0.60, 0.65, 0.70, 0.75, 2.35], 7.8)
    page_break(doc)
    for case_index, (case_dir, profile, results) in enumerate(loaded, 1):
        add_heading(doc, f"{case_index}  {case_dir.name}", 1)
        top = results[0]
        add_text(doc, f"Top1为案例 {top['candidate_id']}；综合 {top['overall']:.3f}，任务书 {top['taskbook_score']:.3f}，面积倍率 {top['area']['ratio']:.2f}x，原型可用性“{top['feasibility']}”。", 11, True, score_color(top["overall"]))
        if all(result["feasibility"] == "不建议直接原型化" for result in results):
            add_callout(doc, "无强匹配", "该目标的Top15仅为相对排序，不得把排名靠前解释为可直接套用的建筑原型。", LIGHT_CORAL, CORAL)
        add_image(doc, case_dir / "03_Top15综合分析图" / "12_目标CSV逻辑拓扑图.png", f"{case_dir.name}｜目标CSV逻辑拓扑（非空间坐标）", 6.1)
        page_break(doc)
        add_image(doc, case_dir / "03_Top15综合分析图" / "11_Top15_origin及案例名称统一索引.png", f"{case_dir.name}｜Top15候选原图统一索引", 6.1)
        page_break(doc)
        add_image(doc, case_dir / "03_Top15综合分析图" / "13_Top15原图与原始拓扑双索引.png", f"{case_dir.name}｜Top15候选原图与原始拓扑双索引", 6.1)
        table_rows = [[r["rank"], r["candidate_id"], f"{r['overall']:.3f}", f"{r['taskbook_score']:.3f}", f"{r['area']['ratio']:.2f}x", r["feasibility"]] for r in results]
        add_table(doc, ["排名", "案例", "综合", "任务书", "面积倍率", "原型可用性"], table_rows, [0.55, 0.75, 0.70, 0.75, 0.85, 2.90], 7.7)
        for result in results[:3]:
            page_break(doc)
            folder = case_dir / "02_Top3重点详细分析图" / f"Rank{result['rank']:02d}_案例{result['candidate_id']}"
            add_heading(doc, f"{case_index}.{int(result['rank'])}  案例 {result['candidate_id']} 深度复核", 2)
            add_image(doc, folder / "09_原始拓扑综合诊断.png", f"案例 {result['candidate_id']}｜目标逻辑拓扑、候选原图、原始拓扑、评分和设计迁移综合诊断", 6.1)
        if case_index < len(loaded):
            page_break(doc)
    add_heading(doc, f"{len(case_dirs) + 1}  建筑师使用边界", 1)
    add_callout(doc, "可借鉴", "把排名靠前案例拆解为功能关系、FOP外围组织、流线层级和运营模块，并回到任务书重新配置面积与容量。")
    add_callout(doc, "不可直接推断", "场地总图、座席视线、疏散、消防、结构、机电、立面和规范合规不能由当前CSV或候选拓扑证明。", LIGHT_CORAL, CORAL)
    save_document(doc, out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="生成任务书驱动图匹配04与05 Word")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--result-dir", type=Path, help="单个目标案例的01-05结果目录")
    group.add_argument("--batch-root", type=Path, help="包含两个或更多目标案例结果目录的批次根目录；生成整合报告")
    args = parser.parse_args()
    if args.batch_root:
        batch_root = args.batch_root.resolve()
        integrated = create_integrated(batch_root, discover_case_dirs(batch_root))
        print(json.dumps({"batch_root": str(batch_root), "integrated": str(integrated)}, ensure_ascii=False, indent=2))
        return
    case_dir = args.result_dir.resolve()
    profile, results, scenarios, weights = load_case(case_dir)
    profile["candidate_root"] = json.loads((case_dir / "01_Top15强匹配数据" / "目标案例基准特征.json").read_text(encoding="utf-8")).get("candidate_root", "未注明")
    ae = create_ae(case_dir, profile, results, scenarios, weights)
    strong = create_strong(case_dir, profile, results, scenarios, weights)
    print(json.dumps({"case": case_dir.name, "ae": str(ae), "strong": str(strong)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
