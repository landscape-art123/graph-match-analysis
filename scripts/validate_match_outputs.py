#!/usr/bin/env python3
"""Validate the standard artifacts emitted by the graph-match-analysis skill."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from result_layout import existing_layout


REQUIRED_CSV_COLUMNS = {
    "排名",
    "候选案例编号",
    "综合相似度",
    "外形边界相似度",
    "边界掩膜IoU",
    "边界轮廓相似度",
    "内部逻辑相似度",
    "方向相似度",
    "功能区相似度",
    "拓扑相似度",
    "FOP层级相似度",
    "面积相似度",
    "全局统计相似度",
    "未匹配目标节点",
}
REQUIRED_JSON_KEYS = {"task", "method", "target_quality", "target_boundary_metrics", "skipped_entries", "input_manifest"}
REQUIRED_DATA_FILES = ("外形边界特征对比.csv", "场馆结构对比表.csv", "拓扑结构对比明细.csv", "功能区覆盖对比表.csv", "节点映射明细.csv", "Top20_多维对比表.csv", "目标案例基准特征.json")
SUMMARY_IMAGES = ("匹配结果摘要图.png", "全量候选_外形-内部一致性散点图.png", "外形边界_Top20对比图.png", "Top20_结构指纹分解图.png", "前10名_外形与内部评分分解.png", "Top20_外形与内部排序对照.png", "Top20_排序稳定性对照.png")
TOP3_IMAGE_OPTIONS = (("图像复核.png",), ("拓扑映射.png", "节点映射.png"), ("外形边界对比.png",), ("内部逻辑对比.png",))


def fail(errors: list[str], message: str) -> None:
    errors.append(message)


def validate_csv(path: Path, errors: list[str]) -> None:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            headers = set(reader.fieldnames or [])
            missing = REQUIRED_CSV_COLUMNS - headers
            if missing:
                fail(errors, f"{path.name} 缺少字段: {', '.join(sorted(missing))}")
            if not next(reader, None):
                fail(errors, f"{path.name} 不包含任何排名记录")
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        fail(errors, f"无法解析 {path.name}: {exc}")


def validate_json(path: Path, errors: list[str]) -> None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            fail(errors, f"{path.name} 顶层必须是对象")
            return
        missing = REQUIRED_JSON_KEYS - payload.keys()
        if missing:
            fail(errors, f"{path.name} 缺少键: {', '.join(sorted(missing))}")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        fail(errors, f"无法解析 {path.name}: {exc}")


def validate_top3(visual_dir: Path, top_k: int, errors: list[str]) -> None:
    if not visual_dir.is_dir():
        fail(errors, "缺少 03_Top3深度分析 目录")
        return

    for rank in range(1, top_k + 1):
        prefix = f"rank_{rank:02d}_candidate_"
        candidates = list(visual_dir.glob(f"{prefix}*_综合对照.png"))
        if len(candidates) != 1:
            fail(errors, f"第 {rank} 名缺少或重复的综合对照图")
            continue
        stem = candidates[0].name.removesuffix("_综合对照.png")
        for suffixes in TOP3_IMAGE_OPTIONS:
            if not any((visual_dir / f"{stem}_{suffix}").is_file() for suffix in suffixes):
                fail(errors, f"第 {rank} 名缺少以下图件之一: {', '.join(suffixes)}")

    if not (visual_dir / "top3_节点映射明细.csv").is_file():
        fail(errors, "缺少 top3_节点映射明细.csv")


def main() -> int:
    parser = argparse.ArgumentParser(description="校验图匹配分析标准交付物")
    parser.add_argument("--result-dir", "--output-dir", dest="result_dir", type=Path, required=True, help="单个目标案例的结果目录")
    parser.add_argument("--top-k", type=int, default=3, help="需要校验的深度可视化排名数量")
    parser.add_argument("--report-file", type=Path, help="覆盖默认的 匹配分析报告.md 位置")
    args = parser.parse_args()

    layout = existing_layout(args.result_dir.resolve())
    errors: list[str] = []
    if not layout.case_dir.is_dir():
        print(f"[失败] 结果目录不存在: {layout.case_dir}")
        return 1
    if args.top_k < 1:
        print("[失败] --top-k 必须大于 0")
        return 1

    for name in ("all_results.csv", "top20_results.csv", "top10_results.csv"):
        path = layout.match_data / name
        if not path.is_file():
            fail(errors, f"缺少 {name}")
        else:
            validate_csv(path, errors)

    details = layout.match_data / "full_match_details.json"
    if not details.is_file():
        fail(errors, "缺少 full_match_details.json")
    else:
        validate_json(details, errors)

    for name in REQUIRED_DATA_FILES:
        if not (layout.match_data / name).is_file():
            fail(errors, f"缺少扩展对比数据: {name}")

    report = args.report_file.resolve() if args.report_file else layout.reports / "匹配分析报告.md"
    if not report.is_file() or report.stat().st_size == 0:
        fail(errors, f"缺少或为空的报告: {report}")

    word_report = layout.reports / "Top10_匹配深度分析报告.docx"
    if not word_report.is_file() or word_report.stat().st_size == 0:
        fail(errors, "缺少或为空的 Top10_匹配深度分析报告.docx")

    for name in SUMMARY_IMAGES:
        if not (layout.figures / name).is_file():
            fail(errors, f"缺少汇总图片: {name}")

    validate_top3(layout.top3_visuals, args.top_k, errors)

    if errors:
        print("[失败] 图匹配结果未通过验收:")
        for error in errors:
            print(f"- {error}")
        return 1

    print(f"[通过] 图匹配结果完整: {layout.case_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
