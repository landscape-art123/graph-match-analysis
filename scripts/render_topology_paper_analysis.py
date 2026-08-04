#!/usr/bin/env python3
"""Render publication-style evidence figures for strict topology-match results."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

from boundary_shape import extract_outer_boundary, mask_for_display
from result_layout import existing_layout
from run_topology_match import graph_from_directory, natural_key


COLORS = {
    "navy": "#17324D", "teal": "#167D78", "coral": "#C65D4A", "gold": "#C99A35",
    "blue": "#4A7FA7", "plum": "#936B8D", "ink": "#26333B", "muted": "#66757F",
    "grid": "#D8E0E4", "pale": "#F3F6F7", "light_teal": "#DDEEEE", "gray": "#98A6AE",
}
FUNCTION_COLORS = {
    "FOP": COLORS["navy"], "Training": COLORS["teal"], "Athlete": COLORS["coral"],
    "Competition Management": COLORS["gold"], "Press and Broadcast": COLORS["plum"],
    "Venue Operations": COLORS["blue"], "VIP": "#698D65", "Commercial": "#B36C8F",
}
DIMENSIONS = ["boundary", "direction", "function", "topology", "depth", "area", "global"]
DIMENSION_LABELS = {
    "boundary": "外形边界", "direction": "方向", "function": "功能", "topology": "拓扑",
    "depth": "FOP层级", "area": "面积", "global": "全局统计", "overall": "综合",
}
COLUMNS = {
    "rank": "排名", "candidate": "候选案例编号", "overall": "综合相似度", "boundary": "外形边界相似度",
    "boundary_iou": "边界掩膜IoU", "boundary_contour": "边界轮廓相似度", "boundary_radial": "边界径向相似度",
    "boundary_geometry": "边界几何相似度", "internal": "内部逻辑相似度", "direction": "方向相似度",
    "function": "功能区相似度", "topology": "拓扑相似度", "depth": "FOP层级相似度",
    "area": "面积相似度", "global": "全局统计相似度", "unmatched": "未匹配目标节点",
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
        "axes.unicode_minus": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": COLORS["grid"], "axes.labelcolor": COLORS["ink"], "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"], "text.color": COLORS["ink"], "font.size": 9,
    })


def clean_id(value: Any) -> str:
    text = str(value)
    return text[:-2] if text.endswith(".0") else text


def value(row: pd.Series, key: str) -> float | None:
    raw = row.get(COLUMNS[key])
    return float(raw) if raw is not None and pd.notna(raw) else None


def read_image(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片：{path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def crop_image(image: np.ndarray) -> np.ndarray:
    mask = np.any(image < 245, axis=2)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return image
    margin = max(12, round(min(image.shape[:2]) * 0.015))
    return image[max(0, ys.min() - margin):min(image.shape[0], ys.max() + margin + 1), max(0, xs.min() - margin):min(image.shape[1], xs.max() + margin + 1)]


def add_panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(0.012, 0.975, label, transform=axis.transAxes, ha="left", va="top", color="white", fontweight="bold", fontsize=11,
              bbox={"boxstyle": "square,pad=0.28", "facecolor": COLORS["navy"], "edgecolor": "none"})


def style_axis(axis: plt.Axes) -> None:
    axis.grid(axis="y", color=COLORS["grid"], linewidth=0.7, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)


def score_bar(axis: plt.Axes, row: pd.Series, title: str = "六维严格评分") -> None:
    scores = [value(row, key) for key in DIMENSIONS]
    ypos = np.arange(len(DIMENSIONS))
    colors = [COLORS["teal"] if score is not None else COLORS["gray"] for score in scores]
    widths = [score if score is not None else 0.0 for score in scores]
    bars = axis.barh(ypos, widths, color=colors, height=0.58, zorder=3)
    for index, score in enumerate(scores):
        if score is None:
            bars[index].set_hatch("///")
            axis.text(0.015, index, "不可用", va="center", ha="left", fontsize=8, color=COLORS["muted"])
        else:
            axis.text(min(score + 0.02, 1.01), index, f"{score:.3f}", va="center", fontsize=8, color=COLORS["ink"])
    axis.set_yticks(ypos, [DIMENSION_LABELS[key] for key in DIMENSIONS])
    axis.set_xlim(0, 1.14)
    axis.set_xlabel("相似度")
    axis.set_title(title, loc="left", fontweight="bold", fontsize=11, color=COLORS["navy"])
    axis.invert_yaxis()
    style_axis(axis)


def make_summary(output_dir: Path, target_dir: Path, candidate_root: Path, results: pd.DataFrame, details: dict[str, Any]) -> None:
    first = results.sort_values(COLUMNS["rank"]).iloc[0]
    candidate_id = clean_id(first[COLUMNS["candidate"]])
    target_image = mask_for_display(extract_outer_boundary(target_dir / "origin.png"))
    candidate_image = mask_for_display(extract_outer_boundary(candidate_root / candidate_id / "origin.png"))
    figure = plt.figure(figsize=(15.4, 8.8), constrained_layout=True)
    grid = GridSpec(2, 3, figure=figure, width_ratios=[1.05, 1.05, 1.25], height_ratios=[1.02, 0.98])
    target_axis, candidate_axis, score_axis = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1]), figure.add_subplot(grid[0, 2])
    text_axis, table_axis = figure.add_subplot(grid[1, :2]), figure.add_subplot(grid[1, 2])
    for axis, image, label, title in ((target_axis, target_image, "A", "目标案例 | 外形边界"), (candidate_axis, candidate_image, "B", f"首位候选 {candidate_id} | 外形边界")):
        axis.imshow(image)
        axis.set_title(title, loc="left", fontweight="bold", fontsize=11, color=COLORS["navy"])
        axis.axis("off")
        add_panel_label(axis, label)
    score_bar(score_axis, first, "C  首位候选的外形与内部评分")
    add_panel_label(score_axis, "C")
    text_axis.axis("off")
    direction_note = "方向字段在目标数据中缺失，方向维度已移除并将其他权重重新归一化。" if value(first, "direction") is None else "方向维度可用，作为严格排序的首要证据。"
    text_axis.text(0.0, 0.95, "外形优先的匹配结论", fontsize=16, fontweight="bold", color=COLORS["navy"], va="top")
    text_axis.text(0.0, 0.70, f"第 1 名为候选 {candidate_id}，综合相似度 {value(first, 'overall'):.3f}，外形边界相似度 {value(first, 'boundary'):.3f}。严格排序先比较外形边界，再比较内部逻辑。", fontsize=10.5, va="top", wrap=True)
    text_axis.text(0.0, 0.44, direction_note, fontsize=9.5, va="top", color=COLORS["muted"], wrap=True)
    text_axis.text(0.0, 0.20, "外形分数只使用最外轮廓掩膜；颜色、文字与内部填色不参与边界评分。", fontsize=10, va="top", color=COLORS["coral"], fontweight="bold")
    table_axis.axis("off")
    table_axis.set_title("D  排名与数据质量", loc="left", fontweight="bold", fontsize=11, color=COLORS["navy"])
    top_rows = results.sort_values(COLUMNS["rank"]).head(5)
    labels = [[f"{int(row[COLUMNS['rank']]):02d}", clean_id(row[COLUMNS["candidate"]]), f"{value(row, 'overall'):.3f}"] for _, row in top_rows.iterrows()]
    table = table_axis.table(cellText=labels, colLabels=["排名", "候选", "综合"], cellLoc="center", colLoc="center", loc="upper center", bbox=[0, 0.25, 1, 0.68])
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor(COLORS["grid"])
        if row == 0:
            cell.set_facecolor(COLORS["navy"])
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        elif row % 2 == 0:
            cell.set_facecolor(COLORS["pale"])
    quality = details.get("target_quality", {})
    table_axis.text(0, 0.08, f"目标有效节点 {quality.get('usable_node_count', '—')} | 有效边 {quality.get('usable_edge_count', '—')} | 候选有效数 {len(results)}", fontsize=8.5, color=COLORS["muted"])
    figure.suptitle("场馆拓扑相似度匹配 | 综合证据摘要", x=0.01, ha="left", fontsize=18, fontweight="bold", color=COLORS["navy"])
    figure.savefig(output_dir / "匹配结果摘要图.png", dpi=230, bbox_inches="tight")
    plt.close(figure)


def make_scatter(output_dir: Path, results: pd.DataFrame) -> None:
    x_key, y_key = "boundary", "internal"
    figure, axis = plt.subplots(figsize=(10.8, 7.2), constrained_layout=True)
    x, y, color = results[COLUMNS[x_key]], results[COLUMNS[y_key]], results[COLUMNS["overall"]]
    points = axis.scatter(x, y, c=color, s=72, cmap="YlGnBu", edgecolors="white", linewidths=0.7, alpha=0.92, zorder=3)
    for _, row in results.nsmallest(3, COLUMNS["rank"]).iterrows():
        axis.annotate(f"#{int(row[COLUMNS['rank']])} {clean_id(row[COLUMNS['candidate']])}", (row[COLUMNS[x_key]], row[COLUMNS[y_key]]), xytext=(6, 6), textcoords="offset points", fontsize=8, color=COLORS["navy"], fontweight="bold")
    axis.axvline(float(x.median()), color=COLORS["grid"], linewidth=1.0, linestyle="--")
    axis.axhline(float(y.median()), color=COLORS["grid"], linewidth=1.0, linestyle="--")
    axis.set_xlabel("外形边界相似度")
    axis.set_ylabel("内部逻辑相似度")
    axis.set_xlim(-0.02, 1.04)
    axis.set_ylim(-0.02, 1.04)
    axis.set_title("全量候选的外形—内部双证据关系", loc="left", fontsize=15, color=COLORS["navy"], fontweight="bold")
    note = "右上象限同时具备较高外形边界与内部逻辑相似度；颜色表示融合后的综合相似度。"
    axis.text(0.0, -0.16, note, transform=axis.transAxes, fontsize=9.5, color=COLORS["muted"])
    style_axis(axis)
    colorbar = figure.colorbar(points, ax=axis, shrink=0.88, pad=0.02)
    colorbar.set_label("综合相似度")
    figure.savefig(output_dir / "全量候选_外形-内部一致性散点图.png", dpi=230, bbox_inches="tight")
    plt.close(figure)


def make_boundary_top20(output_dir: Path, target_dir: Path, candidate_root: Path, results: pd.DataFrame) -> None:
    """Show the target outline beside every Top20 candidate outline on one comparable scale."""
    data = results.sort_values(COLUMNS["rank"]).head(20)
    figure, axes = plt.subplots(5, 5, figsize=(14.6, 13.5), constrained_layout=True)
    target_mask = mask_for_display(extract_outer_boundary(target_dir / "origin.png"))
    panels = [("目标外形", target_mask, None)]
    for _, row in data.iterrows():
        candidate_id = clean_id(row[COLUMNS["candidate"]])
        panels.append((f"#{int(row[COLUMNS['rank']]):02d}  {candidate_id}", mask_for_display(extract_outer_boundary(candidate_root / candidate_id / "origin.png")), row))
    for axis, panel in zip(axes.ravel(), panels):
        title, image, row = panel
        axis.imshow(image)
        axis.axis("off")
        if row is None:
            axis.set_title(title, loc="left", fontweight="bold", color=COLORS["navy"], fontsize=10)
        else:
            axis.set_title(title, loc="left", fontweight="bold", color=COLORS["navy"], fontsize=9)
            axis.text(0.02, 0.03, f"边界 {value(row, 'boundary'):.3f}\nIoU {value(row, 'boundary_iou'):.3f}", transform=axis.transAxes, fontsize=7.4, color=COLORS["ink"], va="bottom", bbox={"boxstyle": "square,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.88})
    for axis in axes.ravel()[len(panels):]:
        axis.axis("off")
    figure.suptitle("外形边界证据 | 目标案例与 Top20 候选的归一化轮廓对比", x=0.01, ha="left", fontsize=17, color=COLORS["navy"], fontweight="bold")
    figure.text(0.01, 0.005, "仅使用每张平面图的最大外部轮廓；已按四分之一旋转与水平镜像寻找最佳掩膜对齐。", fontsize=9.2, color=COLORS["muted"])
    figure.savefig(output_dir / "外形边界_Top20对比图.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def make_structure_fingerprint(output_dir: Path, results: pd.DataFrame, details: dict[str, Any]) -> None:
    records = {clean_id(record["candidate_id"]): record for record in details.get("results", [])}
    data = results.sort_values(COLUMNS["rank"]).head(20)
    labels = ["边界", "IoU", "功能", "FOP邻接", "局部边F1", "FOP功能", "层级功能", "面积", "全局"]
    matrix = []
    rows = []
    for _, row in data.iterrows():
        record = records[clean_id(row[COLUMNS["candidate"]])]
        topology = record["topology_details"]
        matrix.append([
            value(row, "boundary"), value(row, "boundary_iou"), value(row, "function"),
            float(topology["fop_adjacency_match"]), float(topology["local_edge_f1"]),
            float(topology["fop_function_signature"]), float(topology["depth_function_signature"]),
            value(row, "area"), value(row, "global"),
        ])
        rows.append(f"#{int(row[COLUMNS['rank']]):02d} {clean_id(row[COLUMNS['candidate']])}")
    values = np.asarray(matrix, dtype=float)
    figure, axis = plt.subplots(figsize=(13.8, 9.2), constrained_layout=True)
    cmap = plt.colormaps.get_cmap("YlGnBu").copy()
    image = axis.imshow(values, aspect="auto", vmin=0, vmax=1, cmap=cmap)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_yticks(range(len(rows)), rows)
    for y_index in range(values.shape[0]):
        for x_index in range(values.shape[1]):
            axis.text(x_index, y_index, f"{values[y_index, x_index]:.2f}", ha="center", va="center", fontsize=7.4, color="white" if values[y_index, x_index] > 0.60 else COLORS["ink"])
    axis.set_title("Top20 多层结构指纹分解", loc="left", fontsize=16, color=COLORS["navy"], fontweight="bold")
    axis.text(0, -0.10, "外形边界、功能组织、FOP骨架、局部边和层级功能签名被分开呈现，避免单一综合分掩盖结构差异。", transform=axis.transAxes, fontsize=9.2, color=COLORS["muted"])
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.colorbar(image, ax=axis, shrink=0.82, pad=0.015, label="相似度")
    figure.savefig(output_dir / "Top20_结构指纹分解图.png", dpi=230, bbox_inches="tight")
    plt.close(figure)


def make_boundary_internal_rank_comparison(output_dir: Path, results: pd.DataFrame) -> None:
    strict = results.sort_values(COLUMNS["rank"]).head(20).copy()
    boundary_rank = {clean_id(row[COLUMNS["candidate"]]): index + 1 for index, (_, row) in enumerate(results.sort_values([COLUMNS["boundary"], COLUMNS["candidate"]], ascending=[False, True]).iterrows())}
    internal_rank = {clean_id(row[COLUMNS["candidate"]]): index + 1 for index, (_, row) in enumerate(results.sort_values([COLUMNS["internal"], COLUMNS["candidate"]], ascending=[False, True]).iterrows())}
    figure, axis = plt.subplots(figsize=(12.5, 9.3), constrained_layout=True)
    positions = np.arange(len(strict))
    for index, (_, row) in enumerate(strict.iterrows()):
        candidate_id = clean_id(row[COLUMNS["candidate"]])
        left, middle, right = boundary_rank[candidate_id], internal_rank[candidate_id], int(row[COLUMNS["rank"]])
        axis.plot([left, middle, right], [index, index, index], color=COLORS["grid"], linewidth=1.4, zorder=1)
        axis.scatter(left, index, s=42, color=COLORS["coral"], zorder=3)
        axis.scatter(middle, index, s=42, color=COLORS["teal"], zorder=3)
        axis.scatter(right, index, s=42, color=COLORS["navy"], zorder=3)
    axis.set_yticks(positions, [f"#{int(row[COLUMNS['rank']]):02d}  {clean_id(row[COLUMNS['candidate']])}" for _, row in strict.iterrows()])
    axis.invert_yaxis()
    axis.set_xlim(0.5, 20.5)
    axis.set_xticks(range(1, 21))
    axis.set_xlabel("名次（越靠左越优）")
    axis.set_title("Top20 排名证据 | 外形边界、内部逻辑与最终严格排序", loc="left", fontsize=15, color=COLORS["navy"], fontweight="bold")
    axis.legend(handles=[
        plt.Line2D([0], [0], marker="o", linestyle="", color=COLORS["coral"], label="仅外形边界排名"),
        plt.Line2D([0], [0], marker="o", linestyle="", color=COLORS["teal"], label="仅内部逻辑排名"),
        plt.Line2D([0], [0], marker="o", linestyle="", color=COLORS["navy"], label="外形优先严格排名"),
    ], loc="lower right", frameon=False, ncol=3)
    style_axis(axis)
    figure.savefig(output_dir / "Top20_外形与内部排序对照.png", dpi=230, bbox_inches="tight")
    plt.close(figure)


def make_top10_heatmap(output_dir: Path, results: pd.DataFrame) -> None:
    data = results.sort_values(COLUMNS["rank"]).head(10).copy()
    keys = ["overall", *DIMENSIONS]
    values = np.array([[value(row, key) if value(row, key) is not None else np.nan for key in keys] for _, row in data.iterrows()])
    figure = plt.figure(figsize=(14.2, 8.0), constrained_layout=True)
    grid = GridSpec(1, 2, figure=figure, width_ratios=[1.55, 0.75])
    heat_axis, rank_axis = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])
    cmap = plt.colormaps.get_cmap("YlGnBu").copy()
    cmap.set_bad("#D4DCE0")
    image = heat_axis.imshow(values, aspect="auto", vmin=0, vmax=1, cmap=cmap)
    heat_axis.set_xticks(range(len(keys)), [DIMENSION_LABELS[key] for key in keys])
    heat_axis.set_yticks(range(len(data)), [f"#{int(row[COLUMNS['rank']]):02d}  {clean_id(row[COLUMNS['candidate']])}" for _, row in data.iterrows()])
    heat_axis.set_title("A  Top10 外形与六维内部评分分解", loc="left", color=COLORS["navy"], fontweight="bold", fontsize=14)
    for y_index in range(values.shape[0]):
        for x_index in range(values.shape[1]):
            label = "不可用" if np.isnan(values[y_index, x_index]) else f"{values[y_index, x_index]:.2f}"
            heat_axis.text(x_index, y_index, label, ha="center", va="center", fontsize=8, color="white" if not np.isnan(values[y_index, x_index]) and values[y_index, x_index] > 0.57 else COLORS["ink"])
    for edge in heat_axis.spines.values():
        edge.set_visible(False)
    overall = data[COLUMNS["overall"]].to_numpy(dtype=float)
    rank_axis.barh(np.arange(len(data)), overall, color=COLORS["teal"], height=0.64)
    rank_axis.set_yticks(np.arange(len(data)), [clean_id(row[COLUMNS["candidate"]]) for _, row in data.iterrows()])
    rank_axis.invert_yaxis()
    rank_axis.set_xlim(0, max(1.0, float(overall.max()) + 0.12))
    rank_axis.set_xlabel("综合相似度")
    rank_axis.set_title("B  综合得分", loc="left", color=COLORS["navy"], fontweight="bold", fontsize=14)
    for index, score in enumerate(overall):
        rank_axis.text(score + 0.015, index, f"{score:.3f}", va="center", fontsize=8)
    style_axis(rank_axis)
    figure.colorbar(image, ax=heat_axis, shrink=0.84, pad=0.015, label="相似度")
    figure.suptitle("外形优先的场馆匹配 | Top10 多维证据", x=0.01, ha="left", fontsize=17, color=COLORS["navy"], fontweight="bold")
    figure.savefig(output_dir / "前10名_外形与内部评分分解.png", dpi=230, bbox_inches="tight")
    plt.close(figure)


def make_stability(output_dir: Path, results: pd.DataFrame) -> None:
    strict = results.sort_values(COLUMNS["rank"]).copy()
    overall_sorted = strict.sort_values([COLUMNS["overall"], COLUMNS["candidate"]], ascending=[False, True]).reset_index(drop=True)
    overall_rank = {clean_id(row[COLUMNS["candidate"]]): index + 1 for index, (_, row) in enumerate(overall_sorted.iterrows())}
    data = strict.head(20).copy()
    data["综合分排名"] = [overall_rank[clean_id(item)] for item in data[COLUMNS["candidate"]]]
    figure_height = max(7.4, len(data) * 0.38 + 2.2)
    figure, axis = plt.subplots(figsize=(12.2, figure_height), constrained_layout=True)
    positions = np.arange(len(data))
    strict_rank = data[COLUMNS["rank"]].to_numpy(dtype=int)
    weighted_rank = data["综合分排名"].to_numpy(dtype=int)
    for index, (left, right) in enumerate(zip(strict_rank, weighted_rank)):
        color = COLORS["coral"] if abs(left - right) >= 3 else COLORS["teal"]
        axis.plot([left, right], [index, index], color=color, linewidth=2.1, zorder=2)
    axis.scatter(strict_rank, positions, s=46, color=COLORS["navy"], zorder=3, label="严格优先级排名")
    axis.scatter(weighted_rank, positions, s=46, color=COLORS["gold"], zorder=3, label="仅综合分排名")
    axis.set_yticks(positions, [f"{int(row[COLUMNS['rank']]):02d}  {clean_id(row[COLUMNS['candidate']])}" for _, row in data.iterrows()])
    axis.invert_yaxis()
    axis.set_xticks(range(1, min(len(strict), 20) + 1))
    axis.set_xlim(0.5, min(len(strict), 20) + 0.8)
    axis.set_xlabel("排名位置（越靠左越优）")
    axis.set_title("Top20 排序稳定性 | 严格优先级与仅综合分对照", loc="left", fontsize=15, color=COLORS["navy"], fontweight="bold")
    axis.legend(loc="lower right", frameon=False, ncol=2)
    axis.text(0.0, -0.065, "珊瑚色连线表示两种排序相差 3 名或以上；严格排序优先比较可用维度的分箱。", transform=axis.transAxes, fontsize=9, color=COLORS["muted"])
    style_axis(axis)
    figure.savefig(output_dir / "Top20_排序稳定性对照.png", dpi=230, bbox_inches="tight")
    plt.close(figure)


def function_color(name: str) -> str:
    return FUNCTION_COLORS.get(name, "#7A8D9B")


def graph_layout(graph: dict[str, Any], offset: float) -> dict[str, np.ndarray]:
    network = nx.Graph()
    network.add_nodes_from(graph["nodes"])
    network.add_edges_from((left, right) for left, right, _ in graph["edges"])
    positions = nx.spring_layout(network, seed=42, k=1.15 / max(np.sqrt(len(network.nodes)), 1), iterations=180)
    if not positions:
        return {}
    coordinates = np.array(list(positions.values()))
    mean = coordinates.mean(axis=0)
    for node_id, point in positions.items():
        positions[node_id] = (point - mean) * 1.62 + np.array([offset, 0.0])
    return positions


def node_size(node: dict[str, Any]) -> float:
    area = node.get("area") or 0.0
    return float(np.clip(90 + np.sqrt(max(area, 0.0)) * 4.5, 115, 640))


def draw_graph(axis: plt.Axes, graph: dict[str, Any], positions: dict[str, np.ndarray], title: str, unmatched: set[str] | None = None) -> None:
    unmatched = unmatched or set()
    for source, target, weight in graph["edges"]:
        points = np.vstack([positions[source], positions[target]])
        axis.plot(points[:, 0], points[:, 1], color="#AAB7BE" if weight == 1.0 else COLORS["gold"], linewidth=1.25 if weight == 1.0 else 1.0, linestyle="-" if weight == 1.0 else "--", zorder=1)
    for node_id in graph["nodes"]:
        node = graph["nodes"][node_id]
        marker = "X" if node_id in unmatched else "o"
        axis.scatter(*positions[node_id], s=node_size(node), marker=marker, color=function_color(node["function"]), edgecolor="white", linewidth=1.0, zorder=4)
        axis.text(*positions[node_id], node_id, ha="center", va="center", color="white", fontsize=6.6, fontweight="bold", zorder=5)
    axis.text(np.mean([point[0] for point in positions.values()]), -1.62, title, ha="center", va="top", fontsize=10, fontweight="bold", color=COLORS["navy"])


def make_top3_visuals(visual_dir: Path, target_dir: Path, candidate_root: Path, results: pd.DataFrame, details: dict[str, Any]) -> None:
    records = {clean_id(record["candidate_id"]): record for record in details.get("results", [])}
    target_graph = graph_from_directory(target_dir)
    target_image = crop_image(read_image(target_dir / "origin.png"))
    target_boundary = extract_outer_boundary(target_dir / "origin.png")
    mapping_rows: list[dict[str, Any]] = []
    for _, row in results.sort_values(COLUMNS["rank"]).head(3).iterrows():
        rank = int(row[COLUMNS["rank"]])
        candidate_id = clean_id(row[COLUMNS["candidate"]])
        record = records[candidate_id]
        candidate_graph = graph_from_directory(candidate_root / candidate_id)
        candidate_image = crop_image(read_image(candidate_root / candidate_id / "origin.png"))
        candidate_boundary = extract_outer_boundary(candidate_root / candidate_id / "origin.png")
        prefix = f"rank_{rank:02d}_candidate_{candidate_id}"
        figure = plt.figure(figsize=(15.5, 8.1), constrained_layout=True)
        grid = GridSpec(2, 3, figure=figure, height_ratios=[1.08, 0.92], width_ratios=[1, 1, 1.16])
        target_axis, candidate_axis, bar_axis = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1]), figure.add_subplot(grid[:, 2])
        text_axis = figure.add_subplot(grid[1, :2])
        for axis, image, label, title in ((target_axis, target_image, "A", "目标案例 | 图片复核"), (candidate_axis, candidate_image, "B", f"候选 {candidate_id} | 图片复核")):
            axis.imshow(image)
            axis.axis("off")
            axis.set_title(title, loc="left", fontsize=10.5, color=COLORS["navy"], fontweight="bold")
            add_panel_label(axis, label)
        score_bar(bar_axis, row, "C  外形与内部评分")
        add_panel_label(bar_axis, "C")
        text_axis.axis("off")
        top = sorted(((key, score) for key, score in record["dimensions"].items() if score is not None), key=lambda item: item[1], reverse=True)
        strengths = "、".join(f"{DIMENSION_LABELS[key]} {score:.3f}" for key, score in top[:2])
        weaknesses = "、".join(f"{DIMENSION_LABELS[key]} {score:.3f}" for key, score in top[-2:])
        text_axis.text(0, 0.88, f"严格排序第 {rank} 名：候选 {candidate_id} | 综合相似度 {record['overall']:.3f}", fontsize=15, fontweight="bold", color=COLORS["navy"])
        text_axis.text(0, 0.60, f"相对强项：{strengths}。主要限制：{weaknesses}。", fontsize=10.2)
        text_axis.text(0, 0.32, f"未匹配目标节点 {len(record['unmatched_test_nodes'])} 个；候选额外节点 {len(record['candidate_extra_nodes'])} 个。", fontsize=10.2, color=COLORS["muted"])
        text_axis.text(0, 0.08, f"外形边界 {value(row, 'boundary'):.3f} 为首要排序证据；平面图片本身仅作人工复核。", fontsize=9.3, color=COLORS["coral"], fontweight="bold")
        figure.suptitle(f"Top3 深度证据 | #{rank:02d} 候选 {candidate_id}", x=0.01, ha="left", fontsize=18, color=COLORS["navy"], fontweight="bold")
        figure.savefig(visual_dir / f"{prefix}_综合对照.png", dpi=230, bbox_inches="tight")
        plt.close(figure)

        figure, axes = plt.subplots(1, 3, figsize=(15.0, 5.3), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 1.15]})
        for axis, image, title, label in ((axes[0], mask_for_display(target_boundary), "目标外形边界", "A"), (axes[1], mask_for_display(candidate_boundary), f"候选 {candidate_id} 外形边界", "B")):
            axis.imshow(image)
            axis.axis("off")
            axis.set_title(title, loc="left", fontsize=12, fontweight="bold", color=COLORS["navy"])
            add_panel_label(axis, label)
        boundary_keys = [("掩膜 IoU", "mask_iou"), ("轮廓", "contour_similarity"), ("径向", "radial_similarity"), ("几何", "geometry_similarity")]
        boundary_values = [float(record["boundary_details"][key]) for _, key in boundary_keys]
        axes[2].barh(np.arange(len(boundary_keys)), boundary_values, color=[COLORS["teal"], COLORS["blue"], COLORS["gold"], COLORS["plum"]], height=0.62)
        axes[2].set_yticks(np.arange(len(boundary_keys)), [label for label, _ in boundary_keys])
        axes[2].invert_yaxis()
        axes[2].set_xlim(0, 1.13)
        axes[2].set_title("C  外形边界评分分解", loc="left", fontsize=12, fontweight="bold", color=COLORS["navy"])
        for index, score in enumerate(boundary_values):
            axes[2].text(score + 0.02, index, f"{score:.3f}", va="center", fontsize=8)
        style_axis(axes[2])
        figure.suptitle(f"外形边界专项证据 | 第 {rank} 名候选 {candidate_id} | 综合边界分数 {value(row, 'boundary'):.3f}", x=0.01, ha="left", fontsize=16, color=COLORS["navy"], fontweight="bold")
        figure.text(0.01, 0.01, "评分仅比较最大外部轮廓的掩膜、轮廓、径向签名和几何描述子；颜色、文字与内部填色不参与。", fontsize=9.0, color=COLORS["muted"])
        figure.savefig(visual_dir / f"{prefix}_外形边界对比.png", dpi=230, bbox_inches="tight")
        plt.close(figure)

        figure, axes = plt.subplots(1, 2, figsize=(14.2, 7.2), constrained_layout=True)
        for axis, image, title, label in ((axes[0], target_image, "目标案例图片复核", "A"), (axes[1], candidate_image, f"候选 {candidate_id} 图片复核", "B")):
            axis.imshow(image)
            axis.axis("off")
            axis.set_title(title, loc="left", fontweight="bold", color=COLORS["navy"], fontsize=13)
            add_panel_label(axis, label)
        figure.suptitle(f"图片复核 | 目标案例与候选 {candidate_id}", x=0.01, ha="left", fontsize=17, color=COLORS["navy"], fontweight="bold")
        figure.text(0.01, 0.015, "此图仅供人工图像复核，不参与严格拓扑匹配评分。", fontsize=10, color=COLORS["coral"], fontweight="bold")
        figure.savefig(visual_dir / f"{prefix}_图像复核.png", dpi=230, bbox_inches="tight")
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(15.0, 8.5), constrained_layout=True)
        target_positions = graph_layout(target_graph, -1.75)
        candidate_positions = graph_layout(candidate_graph, 2.35)
        unmatched = set(record["unmatched_test_nodes"])
        draw_graph(axis, target_graph, target_positions, "目标拓扑图", unmatched)
        draw_graph(axis, candidate_graph, candidate_positions, f"候选 {candidate_id} 拓扑图")
        for map_row in record["node_mapping_records"]:
            test_id, candidate_node_id = str(map_row["test_node_id"]), map_row["candidate_node_id"]
            if candidate_node_id is None or map_row.get("is_fop"):
                continue
            candidate_node_id = str(candidate_node_id)
            left, right = target_positions[test_id], candidate_positions[candidate_node_id]
            axis.plot([left[0], right[0]], [left[1], right[1]], color=COLORS["teal"], linewidth=0.75, alpha=0.5, zorder=0)
        axis.axis("off")
        axis.set_aspect("equal")
        functions = sorted({node["function"] for node in target_graph["nodes"].values()} | {node["function"] for node in candidate_graph["nodes"].values()})
        handles = [plt.Line2D([0], [0], marker="o", linestyle="", markersize=7, markerfacecolor=function_color(function), markeredgecolor="white", label=function) for function in functions]
        handles.extend([
            plt.Line2D([0], [0], color="#AAB7BE", linewidth=1.4, label="FOP连接（weight=1）"),
            plt.Line2D([0], [0], color=COLORS["gold"], linewidth=1.2, linestyle="--", label="局部连接（weight=0.5）"),
            plt.Line2D([0], [0], color=COLORS["teal"], linewidth=1.1, label="节点映射"),
        ])
        axis.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.10), frameon=False, ncol=min(5, len(handles)), fontsize=8)
        direction_note = "目标数据未提供象限字段，采用确定性拓扑布局展示节点关系，不表示几何方向。"
        axis.text(0.01, 0.985, direction_note, transform=axis.transAxes, va="top", fontsize=9, color=COLORS["muted"])
        axis.set_title(f"节点映射与拓扑证据 | 第 {rank} 名候选 {candidate_id}", loc="left", fontsize=16, color=COLORS["navy"], fontweight="bold")
        topo_path = visual_dir / f"{prefix}_拓扑映射.png"
        figure.savefig(topo_path, dpi=230, bbox_inches="tight")
        plt.close(figure)
        shutil.copyfile(topo_path, visual_dir / f"{prefix}_节点映射.png")

        figure, axes = plt.subplots(1, 2, figsize=(13.6, 6.2), constrained_layout=True)
        internal_keys = [key for key in ("direction", "function", "topology", "depth", "area", "global") if value(row, key) is not None]
        axes[0].barh(np.arange(len(internal_keys)), [value(row, key) for key in internal_keys], color=COLORS["teal"], height=0.62)
        axes[0].set_yticks(np.arange(len(internal_keys)), [DIMENSION_LABELS[key] for key in internal_keys])
        axes[0].invert_yaxis()
        axes[0].set_xlim(0, 1.13)
        axes[0].set_title("A  内部逻辑一级指标", loc="left", fontsize=12, fontweight="bold", color=COLORS["navy"])
        style_axis(axes[0])
        topology_keys = ["fop_adjacency_match", "local_edge_f1", "fop_function_signature", "local_function_pair_signature", "depth_function_signature", "degree_distribution_similarity"]
        topology_labels = ["FOP邻接", "局部边F1", "FOP功能", "局部功能边", "层级功能", "度分布"]
        topology_values = [float(record["topology_details"][key]) for key in topology_keys]
        axes[1].barh(np.arange(len(topology_keys)), topology_values, color=COLORS["blue"], height=0.62)
        axes[1].set_yticks(np.arange(len(topology_keys)), topology_labels)
        axes[1].invert_yaxis()
        axes[1].set_xlim(0, 1.13)
        axes[1].set_title("B  拓扑结构二级证据", loc="left", fontsize=12, fontweight="bold", color=COLORS["navy"])
        style_axis(axes[1])
        figure.suptitle(f"内部逻辑专项证据 | 第 {rank} 名候选 {candidate_id} | 内部逻辑分数 {record['internal_logic_score']:.3f}", x=0.01, ha="left", fontsize=16, color=COLORS["navy"], fontweight="bold")
        figure.savefig(visual_dir / f"{prefix}_内部逻辑对比.png", dpi=230, bbox_inches="tight")
        plt.close(figure)
        for item in record["node_mapping_records"]:
            mapping_rows.append({"排名": rank, "候选案例编号": candidate_id, **item})
    pd.DataFrame(mapping_rows).to_csv(visual_dir / "top3_节点映射明细.csv", index=False, encoding="utf-8-sig")


def make_report(report_dir: Path, figures_dir: Path, visual_dir: Path, results: pd.DataFrame, details: dict[str, Any]) -> None:
    direction_available = results[COLUMNS["direction"]].notna().any()
    top20 = results.sort_values(COLUMNS["rank"]).head(20)
    lines = [
        "# 场馆拓扑匹配分析报告", "", "## 任务与边界", "",
        f"- 任务：{details.get('task', '场馆拓扑相似度匹配')}",
        f"- 有效候选：{len(results)}；跳过候选：{len(details.get('skipped_entries', []))}。",
        "- 首要评分证据为最大外部轮廓的掩膜、轮廓、径向和几何比较；颜色、文字与内部填色不参与外形评分。内部逻辑采用同功能组一对一部分图匹配，FOP 根节点仅对应 FOP 根节点。",
        f"- 方向维度：{'可用' if direction_available else '不可用，已移除并重归一化其余权重'}。", "",
        "## 高级分析图", "", f"![匹配摘要](../{figures_dir.name}/匹配结果摘要图.png)", "", f"![外形与内部双证据](../{figures_dir.name}/全量候选_外形-内部一致性散点图.png)", "", f"![外形 Top20](../{figures_dir.name}/外形边界_Top20对比图.png)", "", f"![结构指纹](../{figures_dir.name}/Top20_结构指纹分解图.png)", "", f"![Top10 评分分解](../{figures_dir.name}/前10名_外形与内部评分分解.png)", "", f"![排序稳定性](../{figures_dir.name}/Top20_外形与内部排序对照.png)", "",
        "## Top20 严格排序", "", "| 排名 | 候选 | 综合 | 外形边界 | 内部逻辑 | 方向 | 功能 | 拓扑 | FOP层级 | 面积 | 全局 | 未匹配目标节点 |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in top20.iterrows():
        cells = []
        for key in ("overall", "boundary", "internal", "direction", "function", "topology", "depth", "area", "global"):
            score = value(row, key)
            cells.append("不可用" if score is None else f"{score:.3f}")
        lines.append(f"| {int(row[COLUMNS['rank']])} | {clean_id(row[COLUMNS['candidate']])} | {' | '.join(cells)} | {int(row[COLUMNS['unmatched']])} |")
    lines.extend([
        "", "## Top3 深度复核", "",
        "以下图片将平面图作为复核资料；节点映射图中的连线来自同功能匈牙利匹配，拓扑布局不代表实际空间方位。", "",
    ])
    for _, row in top20.head(3).iterrows():
        rank, candidate_id = int(row[COLUMNS["rank"]]), clean_id(row[COLUMNS["candidate"]])
        prefix = f"../{visual_dir.name}/rank_{rank:02d}_candidate_{candidate_id}"
        lines.extend([f"### 第 {rank} 名：候选 {candidate_id}", "", f"![综合对照]({prefix}_综合对照.png)", "", f"![外形边界]({prefix}_外形边界对比.png)", "", f"![内部逻辑]({prefix}_内部逻辑对比.png)", "", f"![拓扑映射]({prefix}_拓扑映射.png)", ""])
    lines.extend([
        "## 限制与建议", "", "- 排名解释的是外部边界和当前 CSV 所表达的功能、拓扑、层级、面积和全局统计相似度，不等同于建筑方案的运行、造价或体验等价。",
        "- 目标与候选的面积量纲可能不同；本次采用目标面积尺度 1.0，面积维度结果应连同参数与原始量纲一起阅读。",
        "- 完整节点映射、清洗统计、参数和输入 SHA-256 清单见 `../01_匹配数据/full_match_details.json`，Top10 的逐案例 Word 文档见 `Top10_匹配深度分析报告.docx`。",
    ])
    (report_dir / "匹配分析报告.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成严格拓扑匹配的论文式分析图")
    parser.add_argument("--result-dir", "--output-dir", dest="result_dir", type=Path, required=True, help="目标案例结果目录")
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    args = parser.parse_args()
    configure_style()
    layout = existing_layout(args.result_dir)
    results = pd.read_csv(layout.match_data / "all_results.csv", encoding="utf-8-sig")
    details = json.loads((layout.match_data / "full_match_details.json").read_text(encoding="utf-8"))
    make_summary(layout.figures, args.target_dir, args.candidate_root, results, details)
    make_scatter(layout.figures, results)
    make_boundary_top20(layout.figures, args.target_dir, args.candidate_root, results)
    make_structure_fingerprint(layout.figures, results, details)
    make_boundary_internal_rank_comparison(layout.figures, results)
    make_top10_heatmap(layout.figures, results)
    make_stability(layout.figures, results)
    make_top3_visuals(layout.top3_visuals, args.target_dir, args.candidate_root, results, details)
    make_report(layout.reports, layout.figures, layout.top3_visuals, results, details)
    print(f"[完成] 高级分析图与 Markdown 报告已生成：{layout.case_dir}")


if __name__ == "__main__":
    main()
