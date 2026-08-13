#!/usr/bin/env python3
"""Validate the five-folder taskbook-led graph-match delivery contract."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path

from PIL import Image

from result_layout import existing_layout


DATA_FILES = {
    "Top15_results.csv",
    "Top15_五维对比表.csv",
    "五维定义与权重.csv",
    "任务书需求抽取表.csv",
    "功能区覆盖对比表.csv",
    "关键功能关系合规表.csv",
    "节点映射明细.csv",
    "场馆结构对比表.csv",
    "面积规模对比明细.csv",
    "拓扑结构对比明细.csv",
    "权重敏感性明细.csv",
    "目标案例基准特征.json",
    "匹配结果与任务书证据.json",
}
DIM_LABELS = ["面积规模", "功能构成", "拓扑关系", "FOP层级", "全局结构"]
RAW_TOPOLOGY_COPIES = ("raw_topology_overlay.png", "raw_topology.png")


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or any(not str(name).strip() for name in reader.fieldnames):
            raise ValueError(f"CSV表头为空：{path}")
        return list(reader)


def validate_png(path: Path, errors: list[str]) -> None:
    try:
        with Image.open(path) as image:
            if image.size != (3840, 2160):
                errors.append(f"PNG尺寸不是3840×2160：{path} -> {image.size}")
    except Exception as exc:
        errors.append(f"无法读取PNG：{path} ({exc})")


def validate_origin_copy(folder: Path, errors: list[str]) -> None:
    origin = folder / "origin.png"
    info = folder / "案例信息.json"
    if not origin.is_file() or not info.is_file():
        errors.append(f"缺少origin.png或案例信息.json：{folder}")
        return
    try:
        payload = json.loads(info.read_text(encoding="utf-8"))
        source_value = payload.get("origin.png来源") or payload.get("origin")
        source = Path(str(source_value))
        if not source.is_file():
            errors.append(f"origin来源不存在：{folder} -> {source}")
        elif digest(origin) != digest(source):
            errors.append(f"origin副本哈希不一致：{folder}")
    except Exception as exc:
        errors.append(f"无法核验案例信息：{folder} ({exc})")


def validate_raw_topology_copies(folder: Path, errors: list[str]) -> None:
    info = folder / "案例信息.json"
    if not info.is_file():
        return
    try:
        payload = json.loads(info.read_text(encoding="utf-8"))
        for name in RAW_TOPOLOGY_COPIES:
            source_value = payload.get(f"{name}来源")
            copied = folder / name
            if not source_value:
                errors.append(f"候选缺少原始拓扑证据：{folder} -> {name}")
                continue
            source = Path(str(source_value))
            if not source.is_file() or not copied.is_file():
                errors.append(f"原始拓扑来源或副本不存在：{folder} -> {name}")
            elif digest(source) != digest(copied):
                errors.append(f"原始拓扑副本哈希不一致：{folder} -> {name}")
    except Exception as exc:
        errors.append(f"无法核验原始拓扑证据：{folder} ({exc})")


def validate_docx(path: Path, errors: list[str]) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        errors.append(f"缺少Word：{path}")
        return
    if not zipfile.is_zipfile(path):
        errors.append(f"Word不是有效DOCX包：{path}")
        return
    try:
        with zipfile.ZipFile(path) as archive:
            text = archive.read("word/document.xml").decode("utf-8", errors="replace")
        if any(token in text for token in ("TODO", "TBD", "PLACEHOLDER", "待补充")):
            errors.append(f"Word含占位符：{path}")
    except Exception as exc:
        errors.append(f"无法检查Word：{path} ({exc})")


def validate_data(layout, errors: list[str]) -> list[dict[str, str]]:
    existing = {path.name for path in layout.match_data.iterdir() if path.is_file()} if layout.match_data.is_dir() else set()
    missing = DATA_FILES - existing
    if missing:
        errors.append(f"01缺少文件：{', '.join(sorted(missing))}")
    try:
        top15 = read_csv(layout.match_data / "Top15_results.csv")
        if len(top15) != 15:
            errors.append(f"Top15_results.csv应为15行，当前{len(top15)}行")
        ranks = [int(row["排名"]) for row in top15]
        scores = [float(row["任务书驱动综合匹配度"]) for row in top15]
        if ranks != list(range(1, len(top15) + 1)):
            errors.append("Top15排名不是连续自然数")
        if scores != sorted(scores, reverse=True):
            errors.append("Top15综合分不是降序")
    except Exception as exc:
        errors.append(f"无法检查Top15_results.csv：{exc}")
        top15 = []
    try:
        weights = read_csv(layout.match_data / "五维定义与权重.csv")
        if not math.isclose(sum(float(row["有效权重"]) for row in weights), 1.0, abs_tol=1e-8):
            errors.append("五维权重和不等于1")
        five = read_csv(layout.match_data / "Top15_五维对比表.csv")
        for row in five:
            total = sum(float(row[f"{label}_加权贡献"]) for label in DIM_LABELS)
            if not math.isclose(total, float(row["任务书驱动综合匹配度"]), abs_tol=2e-6):
                errors.append(f"第{row.get('排名')}名贡献和不等于综合分")
    except Exception as exc:
        errors.append(f"无法检查权重/贡献：{exc}")
    for name in DATA_FILES:
        path = layout.match_data / name
        if path.suffix == ".csv" and path.is_file():
            try:
                if not read_csv(path):
                    errors.append(f"CSV无数据行：{path}")
            except Exception as exc:
                errors.append(f"无法解析CSV：{path} ({exc})")
        if path.suffix == ".json" and path.is_file():
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"无法解析JSON：{path} ({exc})")
    return top15


def validate_top3(layout, errors: list[str]) -> None:
    root = layout.top3_visuals
    profile = root / "00_任务书约束画像.png"
    if not profile.is_file():
        errors.append("02缺少00_任务书约束画像.png")
    else:
        validate_png(profile, errors)
    for name in ("Top3_案例名称与原图索引.csv", "Top3_节点映射明细.csv"):
        if not (root / name).is_file():
            errors.append(f"02缺少{name}")
    folders = sorted(path for path in root.glob("Rank*_案例*") if path.is_dir())
    if len(folders) != 3:
        errors.append(f"Top3案例目录应为3个，当前{len(folders)}个")
    for folder in folders:
        validate_origin_copy(folder, errors)
        validate_raw_topology_copies(folder, errors)
        pngs = [path for path in folder.glob("*.png") if path.name not in {"origin.png", *RAW_TOPOLOGY_COPIES}]
        if len(pngs) != 9:
            errors.append(f"Top3候选应有8张多角度独立图和1张原始拓扑综合诊断：{folder} ({len(pngs)})")
        for path in pngs:
            validate_png(path, errors)


def validate_top15(layout, errors: list[str]) -> None:
    root = layout.top15_visuals
    global_pngs = list(root.glob("*.png"))
    if len(global_pngs) != 18:
        errors.append(f"03根目录应有18张全局/证据PNG，当前{len(global_pngs)}张")
    for path in global_pngs:
        validate_png(path, errors)
    if not (root / "Top15_案例名称与原图索引.csv").is_file():
        errors.append("03缺少Top15_案例名称与原图索引.csv")
    candidate_root = root / "Top15匹配案例"
    folders = sorted(path for path in candidate_root.glob("Rank*_案例*") if path.is_dir()) if candidate_root.is_dir() else []
    if len(folders) != 15:
        errors.append(f"Top15案例目录应为15个，当前{len(folders)}个")
    for folder in folders:
        validate_origin_copy(folder, errors)
        validate_raw_topology_copies(folder, errors)
        pngs = [path for path in folder.glob("*.png") if path.name not in {"origin.png", *RAW_TOPOLOGY_COPIES}]
        if len(pngs) != 6:
            errors.append(f"Top15候选应有6张独立分析图：{folder} ({len(pngs)})")
        for path in pngs:
            validate_png(path, errors)


def main() -> int:
    parser = argparse.ArgumentParser(description="校验任务书驱动图匹配01-05交付")
    parser.add_argument("--result-dir", type=Path, required=True, help="单个目标案例结果目录")
    args = parser.parse_args()
    layout = existing_layout(args.result_dir.resolve())
    if not layout.case_dir.is_dir():
        print(f"[失败] 结果目录不存在：{layout.case_dir}")
        return 1
    errors: list[str] = []
    expected_folders = {
        layout.match_data.name, layout.top3_visuals.name, layout.top15_visuals.name,
        layout.ae_report.name, layout.strong_report.name,
    }
    actual_folders = {path.name for path in layout.case_dir.iterdir() if path.is_dir()}
    if expected_folders - actual_folders:
        errors.append(f"缺少01-05文件夹：{', '.join(sorted(expected_folders - actual_folders))}")
    validate_data(layout, errors)
    validate_top3(layout, errors)
    validate_top15(layout, errors)
    validate_docx(layout.ae_report / "04_A-E单项权值放大分类汇总.docx", errors)
    validate_docx(layout.strong_report / "05_Top15带权值强分类汇总.docx", errors)
    if errors:
        print("[失败] 任务书驱动图匹配交付未通过：")
        for error in errors:
            print(f"- {error}")
        return 1
    print(f"[通过] 任务书驱动图匹配交付完整：{layout.case_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
