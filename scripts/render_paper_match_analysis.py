#!/usr/bin/env python3
"""Render publication-style graph-match deliverables from a scored match result."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


COL = {
    "rank": "排名",
    "candidate": "候选案例编号",
    "overall": "形状优先综合相似度",
    "shape": "形状相似度（首要）",
    "structure": "结构相似度（原方法）",
    "function": "功能区相似度",
    "topology": "拓扑相似度",
    "depth": "FOP层级相似度",
    "area": "面积相似度",
    "global": "全局统计相似度",
    "unmatched": "未匹配目标节点",
}
COLORS = {
    "navy": "#17324D",
    "teal": "#1B7F79",
    "coral": "#D66B57",
    "gold": "#D6A84B",
    "blue": "#4B80A8",
    "ink": "#28323C",
    "muted": "#6A7680",
    "grid": "#D9E1E5",
    "pale": "#F4F7F8",
    "plum": "#8D6288",
}
FUNCTION_COLORS = {
    "FOP": COLORS["navy"],
    "Training": COLORS["teal"],
    "Athlete": COLORS["coral"],
    "Competition Management": COLORS["gold"],
    "Press and Broadcast": COLORS["plum"],
    "Venue Operations": COLORS["blue"],
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": COLORS["grid"],
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["muted"],
            "text.color": COLORS["ink"],
            "font.size": 10,
        }
    )


def get_score(row: pd.Series, key: str) -> float:
    return float(row[COL[key]])


def short_id(value: object) -> str:
    text = str(value)
    return text[:-2] if text.endswith(".0") else text


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.01,
        0.98,
        label,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=12,
        fontweight="bold",
        color="white",
        bbox={"boxstyle": "square,pad=0.25", "facecolor": COLORS["navy"], "edgecolor": "none"},
    )


def load_crop(path: Path) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    active = np.any(image < 245, axis=2)
    y, x = np.where(active)
    if len(x) == 0:
        return image
    margin = 10
    x0, x1 = max(0, x.min() - margin), min(image.shape[1], x.max() + margin + 1)
    y0, y1 = max(0, y.min() - margin), min(image.shape[0], y.max() + margin + 1)
    return image[y0:y1, x0:x1]


def normalise_image(image: np.ndarray, size: int = 720) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    y = (size - resized.shape[0]) // 2
    x = (size - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def overlay_images(target_image: np.ndarray, candidate_image: np.ndarray) -> np.ndarray:
    target = normalise_image(target_image)
    candidate = normalise_image(candidate_image)
    target_gray = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    candidate_gray = cv2.cvtColor(candidate, cv2.COLOR_RGB2GRAY)
    target_mask = cv2.dilate(cv2.Canny(cv2.GaussianBlur(target_gray, (3, 3), 0), 35, 100), np.ones((2, 2), np.uint8)) > 0
    candidate_mask = cv2.dilate(cv2.Canny(cv2.GaussianBlur(candidate_gray, (3, 3), 0), 35, 100), np.ones((2, 2), np.uint8)) > 0
    overlay = np.full(target.shape, 250, dtype=np.uint8)
    overlay[target_mask] = (68, 151, 141)
    overlay[candidate_mask] = (206, 98, 117)
    overlay[target_mask & candidate_mask] = (35, 58, 76)
    return overlay


def show_plan(ax: plt.Axes, image: np.ndarray, title: str, label: str) -> None:
    ax.imshow(image)
    ax.set_title(title, loc="left", pad=8, fontsize=11, fontweight="bold")
    ax.set_axis_off()
    add_panel_label(ax, label)


def metric_profile(row: pd.Series) -> list[tuple[str, float, str]]:
    return [
        ("形状", get_score(row, "shape"), COLORS["teal"]),
        ("功能", get_score(row, "function"), COLORS["gold"]),
        ("拓扑", get_score(row, "topology"), COLORS["coral"]),
        ("层级", get_score(row, "depth"), COLORS["blue"]),
        ("面积", get_score(row, "area"), COLORS["plum"]),
        ("全局", get_score(row, "global"), COLORS["navy"]),
    ]


def add_profile(ax: plt.Axes, row: pd.Series, title: str) -> None:
    metrics = metric_profile(row)
    values = [item[1] for item in metrics]
    labels = [item[0] for item in metrics]
    colors = [item[2] for item in metrics]
    positions = np.arange(len(metrics))
    ax.barh(positions, values, color=colors, height=0.55)
    ax.set_yticks(positions, labels)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    for pos, value in zip(positions, values):
        ax.text(min(value + 0.025, 0.97), pos, f"{value:.3f}", va="center", fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)


def plot_summary(output_dir: Path, target_dir: Path, candidate_root: Path, top: pd.Series) -> None:
    candidate_id = short_id(top[COL["candidate"]])
    target_image = load_crop(target_dir / "origin.png")
    candidate_image = load_crop(candidate_root / candidate_id / "origin.png")
    figure = plt.figure(figsize=(16, 8.6), dpi=180)
    grid = figure.add_gridspec(2, 4, height_ratios=[1.2, 1], width_ratios=[1, 1, 1, 1.08], hspace=0.18, wspace=0.15)
    ax_target = figure.add_subplot(grid[0, 0])
    ax_candidate = figure.add_subplot(grid[0, 1])
    ax_overlay = figure.add_subplot(grid[0, 2])
    ax_score = figure.add_subplot(grid[:, 3])
    ax_profile = figure.add_subplot(grid[1, :3])

    show_plan(ax_target, target_image, "目标案例：交大雄安体育馆", "A")
    show_plan(ax_candidate, candidate_image, f"候选案例：{candidate_id}", "B")
    show_plan(ax_overlay, overlay_images(target_image, candidate_image), "归一化形状叠加", "C")
    ax_overlay.text(0.02, -0.10, "青绿：目标    珊瑚：候选    深蓝：重叠", transform=ax_overlay.transAxes, fontsize=8, color=COLORS["muted"])

    ax_score.set_axis_off()
    ax_score.set_facecolor(COLORS["pale"])
    ax_score.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax_score.transAxes, color=COLORS["pale"], zorder=0))
    ax_score.text(0.08, 0.92, "TOP 01 / 形状优先排序", fontsize=10, fontweight="bold", color=COLORS["muted"], transform=ax_score.transAxes)
    ax_score.text(0.08, 0.82, f"候选 {candidate_id}", fontsize=18, fontweight="bold", color=COLORS["navy"], transform=ax_score.transAxes)
    ax_score.text(0.08, 0.64, f"{get_score(top, 'overall'):.3f}", fontsize=38, fontweight="bold", color=COLORS["teal"], transform=ax_score.transAxes)
    ax_score.text(0.08, 0.57, "形状优先综合相似度", fontsize=9, color=COLORS["muted"], transform=ax_score.transAxes)
    score_cards = [("形状", "shape", COLORS["teal"]), ("结构", "structure", COLORS["navy"]), ("功能", "function", COLORS["gold"]), ("拓扑", "topology", COLORS["coral"])]
    for index, (label, key, color) in enumerate(score_cards):
        y = 0.46 - index * 0.10
        value = get_score(top, key)
        ax_score.text(0.08, y, label, fontsize=10, transform=ax_score.transAxes)
        ax_score.add_patch(plt.Rectangle((0.31, y + 0.006), 0.55, 0.024, transform=ax_score.transAxes, color="#DCE5E8", ec="none"))
        ax_score.add_patch(plt.Rectangle((0.31, y + 0.006), 0.55 * value, 0.024, transform=ax_score.transAxes, color=color, ec="none"))
        ax_score.text(0.89, y, f"{value:.3f}", fontsize=10, transform=ax_score.transAxes, ha="right", fontweight="bold")
    ax_score.text(0.08, 0.055, f"未匹配目标节点：{top[COL['unmatched']]}", fontsize=9, color=COLORS["muted"], transform=ax_score.transAxes)

    add_profile(ax_profile, top, "D  匹配证据剖面")
    figure.suptitle("交大雄安体育馆与 L1_TF 体育馆候选库：最优匹配证据图", x=0.055, y=0.98, ha="left", fontsize=16, fontweight="bold", color=COLORS["navy"])
    figure.text(0.055, 0.945, "形状优先综合排序；结构评分用于解释功能、拓扑、层级、面积和全局规模的一致性。", fontsize=9.5, color=COLORS["muted"])
    figure.savefig(output_dir / "匹配结果摘要图.png", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def pareto_frontier(data: pd.DataFrame) -> pd.DataFrame:
    points = data[[COL["shape"], COL["structure"]]].to_numpy()
    keep: list[int] = []
    for index, point in enumerate(points):
        dominates = np.any(np.all(points >= point, axis=1) & np.any(points > point, axis=1))
        if not dominates:
            keep.append(index)
    return data.iloc[keep]


def plot_scatter(output_dir: Path, results: pd.DataFrame) -> None:
    figure = plt.figure(figsize=(15, 7.8), dpi=180)
    grid = figure.add_gridspec(1, 4, width_ratios=[3.35, 0.05, 1.05, 0.04], wspace=0.28)
    ax = figure.add_subplot(grid[0, 0])
    note = figure.add_subplot(grid[0, 2])
    shapes = results[COL["shape"]]
    structures = results[COL["structure"]]
    sizes = 22 + results[COL["overall"]].clip(0, 1) * 170
    scatter = ax.scatter(shapes, structures, c=results[COL["overall"]], s=sizes, cmap="viridis", alpha=0.76, edgecolors="white", linewidths=0.55)
    ax.axvline(shapes.mean(), color=COLORS["muted"], linewidth=0.9, linestyle="--")
    ax.axhline(structures.mean(), color=COLORS["muted"], linewidth=0.9, linestyle="--")
    top10 = results.nsmallest(10, COL["rank"])
    ax.scatter(top10[COL["shape"]], top10[COL["structure"]], s=75, facecolors="none", edgecolors=COLORS["coral"], linewidths=1.4, zorder=3)
    for _, row in top10.iterrows():
        ax.annotate(short_id(row[COL["candidate"]]), (row[COL["shape"]], row[COL["structure"]]), xytext=(4, 4), textcoords="offset points", fontsize=8, color=COLORS["ink"])
    frontier = pareto_frontier(results)
    ax.plot(frontier.sort_values(COL["shape"])[COL["shape"]], frontier.sort_values(COL["shape"])[COL["structure"]], color=COLORS["gold"], linewidth=1.2, alpha=0.8, label="Pareto 前沿")
    ax.set_xlabel("形状相似度（首要）")
    ax.set_ylabel("结构相似度")
    ax.set_xlim(max(0, shapes.min() - 0.03), 1.01)
    ax.set_ylim(max(0, structures.min() - 0.04), 1.01)
    ax.grid(True, color=COLORS["grid"], linewidth=0.75)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    add_panel_label(ax, "A")
    colorbar = figure.colorbar(scatter, ax=ax, fraction=0.035, pad=0.02)
    colorbar.set_label("形状优先综合相似度", fontsize=9)

    note.set_axis_off()
    note.add_patch(plt.Rectangle((0, 0), 1, 1, transform=note.transAxes, facecolor=COLORS["pale"], edgecolor="none"))
    first = results.nsmallest(1, COL["rank"]).iloc[0]
    most_structural = results.nlargest(1, COL["structure"]).iloc[0]
    note.text(0.08, 0.92, "图解读", transform=note.transAxes, fontsize=12, fontweight="bold", color=COLORS["navy"])
    note.text(0.08, 0.80, f"有效候选\n{len(results)} 个", transform=note.transAxes, fontsize=15, fontweight="bold")
    note.text(0.08, 0.64, f"形状优先首位\n{short_id(first[COL['candidate']])}  /  {get_score(first, 'shape'):.3f}", transform=note.transAxes, fontsize=10)
    note.text(0.08, 0.46, f"结构最高\n{short_id(most_structural[COL['candidate']])}  /  {get_score(most_structural, 'structure'):.3f}", transform=note.transAxes, fontsize=10)
    note.text(0.08, 0.26, "圆点面积与颜色均表示\n形状优先综合相似度；\n红圈标示前 10 名。", transform=note.transAxes, fontsize=9, color=COLORS["muted"], linespacing=1.55)
    note.text(0.08, 0.08, "虚线为全体均值", transform=note.transAxes, fontsize=8.5, color=COLORS["muted"])
    figure.suptitle("全量候选的形状—结构双维分布", x=0.055, y=0.98, ha="left", fontsize=16, fontweight="bold", color=COLORS["navy"])
    figure.text(0.055, 0.943, "同时观察轮廓匹配和拓扑结构，可识别“形状高而结构低”或相反的候选。", fontsize=9.5, color=COLORS["muted"])
    figure.savefig(output_dir / "全量候选_形状结构散点图.png", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_breakdown(output_dir: Path, results: pd.DataFrame) -> None:
    top10 = results.nsmallest(10, COL["rank"]).copy()
    keys = ["overall", "shape", "structure", "function", "topology", "depth", "area", "global"]
    labels = ["综合", "形状", "结构", "功能", "拓扑", "层级", "面积", "全局"]
    matrix = np.column_stack([top10[COL[key]].to_numpy() for key in keys])
    figure = plt.figure(figsize=(16, 8.3), dpi=180)
    grid = figure.add_gridspec(1, 2, width_ratios=[1.38, 1], wspace=0.25)
    heat = figure.add_subplot(grid[0, 0])
    bars = figure.add_subplot(grid[0, 1])
    image = heat.imshow(matrix, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    heat.set_xticks(np.arange(len(labels)), labels)
    heat.set_yticks(np.arange(len(top10)), [f"{int(row[COL['rank']]):02d}  |  {short_id(row[COL['candidate']])}" for _, row in top10.iterrows()])
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = matrix[row_index, col_index]
            heat.text(col_index, row_index, f"{value:.2f}", ha="center", va="center", fontsize=8, color="white" if value > 0.6 else COLORS["ink"])
    heat.set_title("A  前 10 名多维评分热图", loc="left", pad=12, fontsize=12, fontweight="bold")
    colorbar = figure.colorbar(image, ax=heat, fraction=0.035, pad=0.02)
    colorbar.set_label("相似度", fontsize=9)
    for spine in heat.spines.values():
        spine.set_visible(False)

    positions = np.arange(len(top10))
    bars.barh(positions + 0.18, top10[COL["overall"]], height=0.34, color=COLORS["teal"], label="综合")
    bars.barh(positions - 0.18, top10[COL["shape"]], height=0.34, color=COLORS["gold"], label="形状")
    bars.set_yticks(positions, [short_id(value) for value in top10[COL["candidate"]]])
    bars.invert_yaxis()
    bars.set_xlim(0, 1.02)
    bars.set_xlabel("相似度")
    bars.xaxis.grid(True, color=COLORS["grid"], linewidth=0.8)
    bars.set_axisbelow(True)
    bars.spines[["top", "right", "left"]].set_visible(False)
    bars.legend(frameon=False, ncols=2, loc="lower right")
    bars.set_title("B  形状优先排序下的综合表现", loc="left", pad=12, fontsize=12, fontweight="bold")
    for pos, (_, row) in enumerate(top10.iterrows()):
        bars.text(get_score(row, "overall") + 0.012, pos + 0.18, f"{get_score(row, 'overall'):.3f}", va="center", fontsize=8)

    figure.suptitle("前 10 名候选的多维评分分解", x=0.055, y=0.98, ha="left", fontsize=16, fontweight="bold", color=COLORS["navy"])
    figure.text(0.055, 0.943, "排名采用形状优先策略：综合分数用于辅助解释，不替代形状优先的排序规则。", fontsize=9.5, color=COLORS["muted"])
    figure.savefig(output_dir / "前10名_多维评分分解.png", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def read_nodes(path: Path) -> pd.DataFrame:
    nodes = pd.read_csv(path, encoding="utf-8-sig")
    if "T/F" in nodes.columns:
        nodes = nodes[nodes["T/F"].astype(str).str.upper().eq("T")].copy()
    nodes["node_id"] = nodes["node_id"].astype(str)
    return nodes


def read_graph(nodes: pd.DataFrame, path: Path) -> nx.Graph:
    edges = pd.read_csv(path, encoding="utf-8-sig")
    graph = nx.Graph()
    graph.add_nodes_from(nodes["node_id"])
    allowed = set(nodes["node_id"])
    for _, edge in edges.iterrows():
        source, target = str(edge["source"]), str(edge["target"])
        if source in allowed and target in allowed:
            graph.add_edge(source, target)
    return graph


def normalise_positions(graph: nx.Graph, offset: float) -> dict[str, tuple[float, float]]:
    raw = nx.spring_layout(graph, seed=17, k=1.3 / max(1, np.sqrt(len(graph))))
    values = np.array(list(raw.values()), dtype=float)
    low, high = values.min(axis=0), values.max(axis=0)
    span = np.where(high - low < 1e-8, 1, high - low)
    return {node: (offset + 0.82 * ((point[0] - low[0]) / span[0]), 0.10 + 0.80 * ((point[1] - low[1]) / span[1])) for node, point in raw.items()}


def plot_node_mapping(output_dir: Path, target_dir: Path, candidate_root: Path, rank: int, record: dict) -> list[dict]:
    candidate_id = str(record["candidate_id"])
    target_nodes = read_nodes(target_dir / "nodes_good.csv")
    candidate_nodes = read_nodes(candidate_root / candidate_id / "nodes_good.csv")
    target_graph = read_graph(target_nodes, target_dir / "edges_good.csv")
    candidate_graph = read_graph(candidate_nodes, candidate_root / candidate_id / "edges_good.csv")
    target_pos = normalise_positions(target_graph, 0.08)
    candidate_pos = normalise_positions(candidate_graph, 1.10)
    target_functions = target_nodes.set_index("node_id")["function"].fillna("Other").to_dict()
    candidate_functions = candidate_nodes.set_index("node_id")["function"].fillna("Other").to_dict()
    figure, ax = plt.subplots(figsize=(15, 7.5), dpi=180)
    ax.set_facecolor("white")
    for graph, positions in ((target_graph, target_pos), (candidate_graph, candidate_pos)):
        for source, target in graph.edges():
            ax.plot([positions[source][0], positions[target][0]], [positions[source][1], positions[target][1]], color="#B8C5CB", linewidth=1.15, zorder=1)
    mapping = {str(key): str(value) for key, value in record.get("mapping", {}).items()}
    for source, target in mapping.items():
        if source in target_pos and target in candidate_pos:
            ax.plot([target_pos[source][0], candidate_pos[target][0]], [target_pos[source][1], candidate_pos[target][1]], color=COLORS["teal"], linewidth=0.8, alpha=0.45, zorder=1)
    for nodes, positions, functions in ((target_nodes, target_pos, target_functions), (candidate_nodes, candidate_pos, candidate_functions)):
        for _, node in nodes.iterrows():
            node_id = str(node["node_id"])
            x, y = positions[node_id]
            color = FUNCTION_COLORS.get(functions[node_id], "#9AA6AC")
            ax.scatter(x, y, s=190 if functions[node_id] == "FOP" else 125, color=color, edgecolor="white", linewidth=1.0, zorder=3)
            ax.text(x, y, node_id, ha="center", va="center", fontsize=7.6, color="white", fontweight="bold", zorder=4)
    ax.text(0.49, 1.02, "目标案例图", ha="center", transform=ax.transAxes, fontsize=13, fontweight="bold", color=COLORS["navy"])
    ax.text(0.77, 1.02, f"候选 {candidate_id} 图", ha="center", transform=ax.transAxes, fontsize=13, fontweight="bold", color=COLORS["navy"])
    ax.text(0.50, -0.08, "青绿色连线表示一对一节点映射；节点颜色表示功能区。", ha="center", transform=ax.transAxes, fontsize=9, color=COLORS["muted"])
    functions = sorted(set(target_functions.values()) | set(candidate_functions.values()))
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=FUNCTION_COLORS.get(name, "#9AA6AC"), markeredgecolor="white", markersize=8, label=name) for name in functions]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.23), ncols=3, frameon=False, fontsize=8)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    figure.suptitle(f"Top {rank:02d}  候选 {candidate_id}：节点映射与拓扑关系", x=0.05, y=0.97, ha="left", fontsize=15, fontweight="bold", color=COLORS["navy"])
    figure.savefig(output_dir / "top3_深度可视化" / f"rank_{rank:02d}_candidate_{candidate_id}_节点映射.png", bbox_inches="tight", facecolor="white")
    plt.close(figure)
    rows: list[dict] = []
    for mapping_record in record.get("node_mapping_records", []):
        rows.append({"排名": rank, "候选案例编号": candidate_id, **mapping_record})
    return rows


def plot_top3_composite(output_dir: Path, target_dir: Path, candidate_root: Path, rank: int, row: pd.Series, record: dict) -> None:
    candidate_id = str(record["candidate_id"])
    target_image = load_crop(target_dir / "origin.png")
    candidate_image = load_crop(candidate_root / candidate_id / "origin.png")
    figure = plt.figure(figsize=(15, 8.6), dpi=180)
    grid = figure.add_gridspec(2, 3, height_ratios=[1.18, 1], width_ratios=[1, 1, 1.2], hspace=0.28, wspace=0.18)
    target_ax = figure.add_subplot(grid[0, 0])
    candidate_ax = figure.add_subplot(grid[0, 1])
    overlay_ax = figure.add_subplot(grid[0, 2])
    profile_ax = figure.add_subplot(grid[1, :2])
    text_ax = figure.add_subplot(grid[1, 2])
    show_plan(target_ax, target_image, "目标案例", "A")
    show_plan(candidate_ax, candidate_image, f"候选 {candidate_id}", "B")
    show_plan(overlay_ax, overlay_images(target_image, candidate_image), "形状叠加", "C")
    add_profile(profile_ax, row, "D  多维匹配证据")
    text_ax.set_axis_off()
    text_ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=text_ax.transAxes, color=COLORS["pale"], zorder=0))
    text_ax.text(0.08, 0.87, f"Rank {rank:02d}  /  {candidate_id}", transform=text_ax.transAxes, fontsize=15, fontweight="bold", color=COLORS["navy"])
    text_ax.text(0.08, 0.68, f"{get_score(row, 'overall'):.3f}", transform=text_ax.transAxes, fontsize=31, fontweight="bold", color=COLORS["teal"])
    text_ax.text(0.08, 0.60, "形状优先综合相似度", transform=text_ax.transAxes, fontsize=9, color=COLORS["muted"])
    text_ax.text(0.08, 0.45, f"形状  {get_score(row, 'shape'):.3f}\n结构  {get_score(row, 'structure'):.3f}", transform=text_ax.transAxes, fontsize=12, linespacing=1.6)
    unmatched = record.get("unmatched_test_nodes") or row[COL["unmatched"]]
    text_ax.text(0.08, 0.17, f"未匹配目标节点\n{unmatched}", transform=text_ax.transAxes, fontsize=9.5, color=COLORS["muted"], linespacing=1.5)
    figure.suptitle(f"Top {rank:02d}  候选 {candidate_id}：形状与拓扑联合对照", x=0.055, y=0.98, ha="left", fontsize=16, fontweight="bold", color=COLORS["navy"])
    figure.savefig(output_dir / "top3_深度可视化" / f"rank_{rank:02d}_candidate_{candidate_id}_综合对照.png", bbox_inches="tight", facecolor="white")
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(8.5, 7.2), dpi=180)
    ax.imshow(overlay_images(target_image, candidate_image))
    ax.set_axis_off()
    ax.set_title(f"Top {rank:02d}  候选 {candidate_id}：归一化形状叠加", loc="left", fontsize=14, fontweight="bold", color=COLORS["navy"], pad=14)
    ax.text(0.02, 0.02, "青绿：目标  |  珊瑚：候选  |  深蓝：重叠", transform=ax.transAxes, fontsize=9, color="white", bbox={"facecolor": COLORS["navy"], "edgecolor": "none", "pad": 4})
    figure.savefig(output_dir / "top3_深度可视化" / f"rank_{rank:02d}_candidate_{candidate_id}_形状叠加.png", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(target_dir: Path, candidate_root: Path, result_records: list[dict]) -> dict:
    paths = [target_dir / name for name in ("nodes_good.csv", "edges_good.csv", "origin.png")]
    for record in result_records:
        candidate_dir = candidate_root / str(record["candidate_id"])
        paths.extend(candidate_dir / name for name in ("nodes_good.csv", "edges_good.csv", "origin.png"))
    entries = [{"path": str(path), "sha256": file_digest(path), "bytes": path.stat().st_size} for path in paths if path.is_file()]
    whole = hashlib.sha256("".join(item["sha256"] for item in entries).encode("ascii")).hexdigest()
    return {"files_hashed": len(entries), "aggregate_sha256": whole, "entries": entries}


def markdown_table(results: pd.DataFrame) -> str:
    headers = ["排名", "候选", "综合", "形状", "结构", "功能", "拓扑", "层级", "面积", "未匹配目标节点"]
    lines = ["|" + "|".join(headers) + "|", "|" + "|".join(["---:"] * len(headers)) + "|"]
    for _, row in results.nsmallest(10, COL["rank"]).iterrows():
        fields = [
            str(int(row[COL["rank"]])),
            short_id(row[COL["candidate"]]),
            f"{get_score(row, 'overall'):.4f}",
            f"{get_score(row, 'shape'):.4f}",
            f"{get_score(row, 'structure'):.4f}",
            f"{get_score(row, 'function'):.4f}",
            f"{get_score(row, 'topology'):.4f}",
            f"{get_score(row, 'depth'):.4f}",
            f"{get_score(row, 'area'):.4f}",
            str(row[COL["unmatched"]]),
        ]
        lines.append("|" + "|".join(fields) + "|")
    return "\n".join(lines)


def write_report(output_dir: Path, target_dir: Path, candidate_root: Path, results: pd.DataFrame, details: dict, run_date: str) -> None:
    first = results.nsmallest(1, COL["rank"]).iloc[0]
    top3 = results.nsmallest(3, COL["rank"])
    reference = results.nlargest(1, COL["overall"]).iloc[0]
    report = f"""# 交大雄安体育馆图匹配分析报告

## 1. 任务范围

- 运行日期：{run_date}
- 目标案例：`{target_dir}`
- 候选库：`{candidate_root}`
- 有效候选：{len(results)} 个；评分结果来自与上述目标和候选库对应的既有匹配明细，并在本次运行中复核了输入文件清单。

![匹配结果摘要](匹配结果摘要图.png)

## 2. 方法与数据质量

排序遵循**形状优先**原则：形状得分由轮廓交并比、投影分布、长宽比、空间占据和质心对齐构成；最终综合分由形状 60% 与结构 40% 构成。结构侧包含功能区、拓扑/FOP 邻接、层级、面积与全局统计。目标与候选 CSV 均未提供 `quadrant`，因此该维度被排除，其他结构维度重新归一化。

本次将目标和所有有效候选的 `nodes_good.csv`、`edges_good.csv` 与 `origin.png` 写入 SHA-256 输入清单。缺少完整图数据的条目保留在 `full_match_details.json` 的 `skipped_entries`，未被视作零分候选。

## 3. 全量分布

![形状与结构散点图](全量候选_形状结构散点图.png)

候选 **{short_id(first[COL['candidate']])}** 在形状优先排序中居首，形状相似度为 **{get_score(first, 'shape'):.3f}**，功能区相似度为 **{get_score(first, 'function'):.3f}**。其拓扑与面积得分分别为 **{get_score(first, 'topology'):.3f}** 和 **{get_score(first, 'area'):.3f}**，说明平面形状与功能覆盖较接近，但邻接关系和面积比例仍存在差异。

综合得分最高的候选为 **{short_id(reference[COL['candidate']])}**（{get_score(reference, 'overall'):.3f}）。它未位居第 1 名的原因是本任务按形状优先规则排序，而非按连续综合分直接排序。

## 4. 前 10 名比较

![前 10 名评分分解](前10名_多维评分分解.png)

{markdown_table(results)}

## 5. Top 3 深度对照

"""
    for _, row in top3.iterrows():
        rank = int(row[COL["rank"]])
        candidate_id = short_id(row[COL["candidate"]])
        report += f"""### Top {rank:02d}: 候选 {candidate_id}

综合得分 {get_score(row, 'overall'):.3f}，形状得分 {get_score(row, 'shape'):.3f}，结构得分 {get_score(row, 'structure'):.3f}；未匹配目标节点：{row[COL['unmatched']]}。

![综合对照](top3_深度可视化/rank_{rank:02d}_candidate_{candidate_id}_综合对照.png)

![节点映射](top3_深度可视化/rank_{rank:02d}_candidate_{candidate_id}_节点映射.png)

"""
    report += """## 6. 局限性与建议

该结果刻画的是图像形状、功能节点和拓扑关系的相似性，不能直接推断建筑方案在运行效率、造价或使用体验上的确定等价性。建议优先复核 Top 3 的低分维度，尤其是 FOP 邻接、局部邻域和面积比例；当补充 `quadrant` 或更细粒度的空间方向数据后，可重新计算方向相似度以增强区位解释能力。
"""
    (output_dir / "匹配分析报告.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="将图匹配评分结果渲染为论文式分析图与报告")
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--results-csv", type=Path, required=True)
    parser.add_argument("--details-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-date", default=datetime.now().strftime("%Y-%m-%d"))
    args = parser.parse_args()

    configure_style()
    required_columns = set(COL.values())
    results = pd.read_csv(args.results_csv, encoding="utf-8-sig")
    missing = required_columns - set(results.columns)
    if missing:
        raise ValueError(f"评分表缺少字段: {', '.join(sorted(missing))}")
    results = results.sort_values(COL["rank"]).reset_index(drop=True)
    details = json.loads(args.details_json.read_text(encoding="utf-8"))
    result_records = details.get("results", [])
    record_by_id = {str(item["candidate_id"]): item for item in result_records}
    if len(record_by_id) < 3:
        raise ValueError("匹配明细不足以生成 Top 3 可视化")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    visual_dir = output_dir / "top3_深度可视化"
    visual_dir.mkdir(exist_ok=True)
    shutil.copy2(args.results_csv, output_dir / "all_results.csv")
    results.head(10).to_csv(output_dir / "top10_results.csv", index=False, encoding="utf-8-sig")

    for record in result_records:
        record["candidate_dir"] = str(args.candidate_root / str(record["candidate_id"]))
    details["task"] = "交大雄安体育馆目标案例与 L1_TF（缓存区替换FOP）体育馆候选库"
    details["analysis_rendering"] = {
        "run_date": args.run_date,
        "score_source": str(args.details_json),
        "score_table": str(args.results_csv),
        "target_dir": str(args.target_dir),
        "candidate_root": str(args.candidate_root),
        "rendering": "publication-style figures, report, and top-3 mapping visualisations",
    }
    details["input_manifest"] = build_manifest(args.target_dir, args.candidate_root, result_records)

    plot_summary(output_dir, args.target_dir, args.candidate_root, results.iloc[0])
    plot_scatter(output_dir, results)
    plot_breakdown(output_dir, results)
    mapping_rows: list[dict] = []
    for _, row in results.head(3).iterrows():
        rank = int(row[COL["rank"]])
        candidate_id = short_id(row[COL["candidate"]])
        record = record_by_id[candidate_id]
        plot_top3_composite(output_dir, args.target_dir, args.candidate_root, rank, row, record)
        mapping_rows.extend(plot_node_mapping(output_dir, args.target_dir, args.candidate_root, rank, record))
    pd.DataFrame(mapping_rows).to_csv(visual_dir / "top3_节点映射明细.csv", index=False, encoding="utf-8-sig")
    (output_dir / "full_match_details.json").write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(output_dir, args.target_dir, args.candidate_root, results, details, args.run_date)
    print(f"[完成] 已生成论文式图匹配分析：{output_dir}")


if __name__ == "__main__":
    main()
