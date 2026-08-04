#!/usr/bin/env python3
"""Run strict, explainable partial topology matching for venue graphs.

The script deliberately never inspects plan images while scoring.  Images are a
separate review artefact created by the renderer.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from boundary_shape import compare_outer_boundaries, extract_outer_boundary
from result_layout import ResultLayout, new_layout


DIMENSION_WEIGHTS = {
    "boundary": 0.48,
    "direction": 0.10,
    "function": 0.15,
    "topology": 0.13,
    "depth": 0.05,
    "area": 0.05,
    "global": 0.04,
}
NODE_PAIR_WEIGHTS = {
    "direction": 0.52,
    "fop_adjacency": 0.22,
    "neighborhood": 0.10,
    "depth": 0.08,
    "area": 0.08,
}
DIMENSION_ORDER = ["boundary", "direction", "function", "topology", "depth", "area", "global"]
OUTPUT_COLUMNS = [
    "排名", "候选案例编号", "综合相似度", "外形边界相似度", "边界掩膜IoU", "边界Dice系数",
    "边界轮廓相似度", "边界径向相似度", "边界几何相似度", "内部逻辑相似度", "方向相似度",
    "功能区相似度", "拓扑相似度", "FOP层级相似度", "面积相似度", "全局统计相似度",
    "未匹配目标节点", "候选额外节点", "严格排序分箱",
]


def canonical_id(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if re.fullmatch(r"[+-]?\d+(?:\.0+)?", text):
        return str(int(float(text)))
    return text


def natural_key(value: Any) -> tuple[int, Any]:
    text = canonical_id(value)
    return (0, int(text)) if re.fullmatch(r"-?\d+", text) else (1, text)


def finite_float(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def percent_value(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    is_percent = text.endswith("%")
    number = finite_float(text[:-1] if is_percent else text)
    if number is None:
        return None
    return number / 100.0 if is_percent or number > 1 else number


def parse_quadrant(value: Any) -> tuple[int, ...] | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    numbers = re.findall(r"(?<!\d)([0-4])(?!\d)", str(value))
    result = sorted({int(number) for number in numbers})
    return tuple(result) if result else None


def read_csv(path: Path) -> tuple[pd.DataFrame, str]:
    errors: list[str] = []
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding), encoding
        except UnicodeDecodeError as exc:
            errors.append(f"{encoding}: {exc}")
    raise ValueError(f"无法读取 {path}: {'; '.join(errors)}")


def normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "node": "node_id", "id": "node_id", "功能": "function", "功能区": "function",
        "面积": "area", "面积占比": "area_percent", "area_percentage": "area_percent",
        "象限": "quadrant", "方向": "quadrant", "source_id": "source", "target_id": "target",
        "边权重": "weight", "权重": "weight", "t/f": "T/F", "TF": "T/F",
    }
    renamed = {}
    for column in frame.columns:
        clean = str(column).strip()
        renamed[column] = aliases.get(clean, clean)
    return frame.rename(columns=renamed)


def ratio_similarity(left: float | None, right: float | None, half_ratio: float = 3.0) -> float:
    if left is None or right is None or left < 0 or right < 0:
        return 0.0
    if left == 0 and right == 0:
        return 1.0
    if left <= 0 or right <= 0:
        return 0.0
    ratio = max(left, right) / min(left, right)
    return float(2.0 ** (-math.log(ratio) / math.log(half_ratio)))


def counter_jaccard(left: Counter[str], right: Counter[str]) -> float:
    keys = set(left) | set(right)
    if not keys:
        return 1.0
    overlap = sum(min(left[key], right[key]) for key in keys)
    union = sum(max(left[key], right[key]) for key in keys)
    return overlap / union if union else 1.0


def count_distribution_similarity(left: Counter[str] | dict[str, int], right: Counter[str] | dict[str, int]) -> float:
    left_counter, right_counter = Counter(left), Counter(right)
    left_total, right_total = sum(left_counter.values()), sum(right_counter.values())
    if left_total == 0 and right_total == 0:
        return 1.0
    if left_total == 0 or right_total == 0:
        return 0.0
    keys = set(left_counter) | set(right_counter)
    distance = sum(abs(left_counter[key] / left_total - right_counter[key] / right_total) for key in keys)
    return float(max(0.0, 1.0 - distance / 2.0))


def quadrant_similarity(left: tuple[int, ...] | None, right: tuple[int, ...] | None) -> float | None:
    if not left or not right:
        return None

    def one_way(source: tuple[int, ...], target: tuple[int, ...]) -> float:
        scores = []
        for value in source:
            best = 0.0
            for other in target:
                if value == other:
                    score = 1.0
                elif value == 0 or other == 0:
                    score = 0.0
                else:
                    distance = min((value - other) % 4, (other - value) % 4)
                    score = 0.35 if distance == 1 else 0.0
                best = max(best, score)
            scores.append(best)
        return float(np.mean(scores)) if scores else 0.0

    return (one_way(left, right) + one_way(right, left)) / 2.0


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def graph_structural_metrics(
    nodes: dict[str, dict[str, Any]],
    edges: list[tuple[str, str, float]],
    fop: str,
    non_fop: list[str],
    depth: dict[str, int | None],
    fop_adjacent: dict[str, bool],
) -> dict[str, Any]:
    """Structural signatures used to strengthen topology comparison and audit tables."""
    degree = Counter()
    local_function_pairs: Counter[str] = Counter()
    fop_function_counts: Counter[str] = Counter()
    for source, target, weight in edges:
        degree[source] += 1
        degree[target] += 1
        if weight == 0.5:
            pair = "|".join(sorted((nodes[source]["function"], nodes[target]["function"])))
            local_function_pairs[pair] += 1
        else:
            other = target if source == fop else source
            fop_function_counts[nodes[other]["function"]] += 1
    depth_function_counts: Counter[str] = Counter()
    depth_counts: Counter[str] = Counter()
    for node_id in non_fop:
        node_depth = depth[node_id]
        depth_name = "unreachable" if node_depth is None else str(node_depth)
        depth_counts[depth_name] += 1
        depth_function_counts[f"{nodes[node_id]['function']}@{depth_name}"] += 1
    adjacency: dict[str, list[str]] = defaultdict(list)
    for source, target, _ in edges:
        adjacency[source].append(target)
        adjacency[target].append(source)
    seen: set[str] = set()
    component_count = 0
    for node_id in nodes:
        if node_id in seen:
            continue
        component_count += 1
        queue = deque([node_id])
        seen.add(node_id)
        while queue:
            current = queue.popleft()
            for next_id in adjacency[current]:
                if next_id not in seen:
                    seen.add(next_id)
                    queue.append(next_id)
    function_counts = Counter(nodes[node_id]["function"] for node_id in non_fop)
    total = sum(function_counts.values())
    entropy = -sum((count / total) * math.log(count / total) for count in function_counts.values()) if total else 0.0
    possible_edges = len(nodes) * (len(nodes) - 1) / 2
    return {
        "node_count": len(non_fop),
        "edge_count": len(edges),
        "fop_degree": sum(fop_adjacent[node_id] for node_id in non_fop),
        "local_edge_count": sum(weight == 0.5 for _, _, weight in edges),
        "mean_degree": float(np.mean([degree[node_id] for node_id in nodes])) if nodes else 0.0,
        "max_degree": max(degree.values(), default=0),
        "density": len(edges) / possible_edges if possible_edges else 0.0,
        "component_count": component_count,
        "mean_depth": float(np.mean([depth[node_id] for node_id in non_fop if depth[node_id] is not None])) if any(depth[node_id] is not None for node_id in non_fop) else 0.0,
        "max_depth": max((depth[node_id] or 0 for node_id in non_fop), default=0),
        "fop_adjacency_ratio": sum(fop_adjacent[node_id] for node_id in non_fop) / len(non_fop) if non_fop else 1.0,
        "function_entropy": entropy,
        "function_counts": dict(function_counts),
        "fop_function_counts": dict(fop_function_counts),
        "local_function_pairs": dict(local_function_pairs),
        "depth_function_counts": dict(depth_function_counts),
        "depth_counts": dict(depth_counts),
        "degree_counts": dict(Counter(str(degree[node_id]) for node_id in non_fop)),
    }


def graph_from_directory(directory: Path) -> dict[str, Any]:
    node_path = directory / "nodes_good.csv"
    edge_path = directory / "edges_good.csv"
    raw_nodes, node_encoding = read_csv(node_path)
    raw_edges, edge_encoding = read_csv(edge_path)
    nodes_frame = normalise_columns(raw_nodes)
    edges_frame = normalise_columns(raw_edges)
    if not {"node_id", "function"}.issubset(nodes_frame.columns):
        raise ValueError("nodes_good.csv 缺少 node_id 或 function")
    if not {"source", "target", "weight"}.issubset(edges_frame.columns):
        raise ValueError("edges_good.csv 缺少 source、target 或 weight")

    quality: dict[str, Any] = {
        "node_encoding": node_encoding,
        "edge_encoding": edge_encoding,
        "raw_node_count": int(len(nodes_frame)),
        "raw_edge_count": int(len(edges_frame)),
        "dropped_f_nodes": 0,
        "dropped_invalid_nodes": 0,
        "dropped_invalid_edges": 0,
        "dropped_self_loops": 0,
        "dropped_duplicate_edges": 0,
        "dropped_bad_weight_semantics": 0,
    }
    nodes: dict[str, dict[str, Any]] = {}
    for _, row in nodes_frame.iterrows():
        node_id = canonical_id(row.get("node_id"))
        function = str(row.get("function", "")).strip()
        tf_value = str(row.get("T/F", "")).strip().upper()
        if tf_value == "F":
            quality["dropped_f_nodes"] += 1
            continue
        if not node_id or not function or node_id in nodes:
            quality["dropped_invalid_nodes"] += 1
            continue
        nodes[node_id] = {
            "node_id": node_id,
            "function": function,
            "area": finite_float(row.get("area")),
            "area_percent": percent_value(row.get("area_percent")),
            "quadrant": parse_quadrant(row.get("quadrant")),
        }
    fops = [node_id for node_id, node in nodes.items() if node_id == "0" and node["function"].upper() == "FOP"]
    if len(fops) != 1:
        raise ValueError("FOP 根节点必须唯一，且 node_id=0、function=FOP")
    fop = fops[0]
    edges: list[tuple[str, str, float]] = []
    seen: set[tuple[str, str, float]] = set()
    for _, row in edges_frame.iterrows():
        source, target = canonical_id(row.get("source")), canonical_id(row.get("target"))
        weight = finite_float(row.get("weight"))
        if source not in nodes or target not in nodes or weight is None:
            quality["dropped_invalid_edges"] += 1
            continue
        if source == target:
            quality["dropped_self_loops"] += 1
            continue
        if not (math.isclose(weight, 1.0) or math.isclose(weight, 0.5)):
            quality["dropped_bad_weight_semantics"] += 1
            continue
        touches_fop = source == fop or target == fop
        if (math.isclose(weight, 1.0) and not touches_fop) or (math.isclose(weight, 0.5) and touches_fop):
            quality["dropped_bad_weight_semantics"] += 1
            continue
        a, b = sorted((source, target), key=natural_key)
        edge = (a, b, 1.0 if math.isclose(weight, 1.0) else 0.5)
        if edge in seen:
            quality["dropped_duplicate_edges"] += 1
            continue
        seen.add(edge)
        edges.append(edge)

    adjacency: dict[str, list[str]] = defaultdict(list)
    local_neighbors: dict[str, Counter[str]] = {node_id: Counter() for node_id in nodes}
    fop_adjacent = {node_id: False for node_id in nodes}
    local_edges: set[tuple[str, str]] = set()
    fop_edges = 0
    for source, target, weight in edges:
        adjacency[source].append(target)
        adjacency[target].append(source)
        if weight == 1.0:
            other = target if source == fop else source
            fop_adjacent[other] = True
            fop_edges += 1
        else:
            local_edges.add((source, target))
            local_neighbors[source][nodes[target]["function"]] += 1
            local_neighbors[target][nodes[source]["function"]] += 1
    depth: dict[str, int | None] = {node_id: None for node_id in nodes}
    depth[fop] = 0
    queue: deque[str] = deque([fop])
    while queue:
        current = queue.popleft()
        for next_id in adjacency[current]:
            if depth[next_id] is None:
                depth[next_id] = int(depth[current] or 0) + 1
                queue.append(next_id)
    non_fop = [node_id for node_id in nodes if node_id != fop]
    total_area = sum(node["area"] or 0.0 for node_id, node in nodes.items() if node_id != fop)
    for node_id in non_fop:
        node = nodes[node_id]
        if node["area_percent"] is None and total_area > 0 and node["area"] is not None:
            node["area_share"] = node["area"] / total_area
        else:
            node["area_share"] = node["area_percent"]
    quality.update({
        "usable_node_count": len(nodes),
        "usable_non_fop_node_count": len(non_fop),
        "usable_edge_count": len(edges),
        "fop_edge_count": fop_edges,
        "local_edge_count": len(local_edges),
        "unreachable_non_fop_nodes": sum(depth[node_id] is None for node_id in non_fop),
        "direction_node_count": sum(nodes[node_id]["quadrant"] is not None for node_id in non_fop),
    })
    structural_metrics = graph_structural_metrics(nodes, edges, fop, non_fop, depth, fop_adjacent)
    return {
        "directory": directory,
        "nodes": nodes,
        "edges": edges,
        "fop": fop,
        "non_fop": sorted(non_fop, key=natural_key),
        "fop_adjacent": fop_adjacent,
        "local_neighbors": local_neighbors,
        "local_edges": local_edges,
        "depth": depth,
        "structural_metrics": structural_metrics,
        "quality": quality,
    }


def pair_components(test: dict[str, Any], candidate: dict[str, Any], test_id: str, candidate_id: str, area_half_ratio: float, target_area_scale: float) -> dict[str, float | None]:
    test_node, candidate_node = test["nodes"][test_id], candidate["nodes"][candidate_id]
    direction = quadrant_similarity(test_node["quadrant"], candidate_node["quadrant"])
    fop_adjacency = 1.0 if test["fop_adjacent"][test_id] == candidate["fop_adjacent"][candidate_id] else 0.0
    neighborhood = counter_jaccard(test["local_neighbors"][test_id], candidate["local_neighbors"][candidate_id])
    test_depth, candidate_depth = test["depth"][test_id], candidate["depth"][candidate_id]
    depth = 0.0 if test_depth is None or candidate_depth is None else 1.0 / (1.0 + abs(test_depth - candidate_depth))
    raw_area = ratio_similarity((test_node["area"] or 0.0) * target_area_scale, candidate_node["area"], area_half_ratio)
    share_area = ratio_similarity(test_node["area_share"], candidate_node["area_share"], area_half_ratio)
    area = 0.7 * raw_area + 0.3 * share_area
    components: dict[str, float | None] = {
        "direction": direction,
        "fop_adjacency": fop_adjacency,
        "neighborhood": neighborhood,
        "depth": depth,
        "area": area,
    }
    weights = {key: value for key, value in NODE_PAIR_WEIGHTS.items() if components[key] is not None}
    node_score = sum(float(components[key]) * weight for key, weight in weights.items()) / sum(weights.values())
    components["node_score"] = node_score
    return components


def function_score(test: dict[str, Any], candidate: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    test_counts = Counter(test["nodes"][node_id]["function"] for node_id in test["non_fop"])
    candidate_counts = Counter(candidate["nodes"][node_id]["function"] for node_id in candidate["non_fop"])
    types = sorted(test_counts)
    type_recall = sum(candidate_counts[function] > 0 for function in types) / len(types) if types else 1.0
    count_recall = sum(min(test_counts[function], candidate_counts[function]) for function in types) / sum(test_counts.values()) if test_counts else 1.0
    share_similarity = count_distribution_similarity(test_counts, candidate_counts)
    fop_function_similarity = count_distribution_similarity(
        test["structural_metrics"]["fop_function_counts"], candidate["structural_metrics"]["fop_function_counts"]
    )
    score = 0.25 * type_recall + 0.35 * count_recall + 0.25 * share_similarity + 0.15 * fop_function_similarity
    test_function_areas = {
        function: sum(test["nodes"][node_id]["area"] or 0.0 for node_id in test["non_fop"] if test["nodes"][node_id]["function"] == function)
        for function in test_counts
    }
    candidate_function_areas = {
        function: sum(candidate["nodes"][node_id]["area"] or 0.0 for node_id in candidate["non_fop"] if candidate["nodes"][node_id]["function"] == function)
        for function in candidate_counts
    }
    return score, {
        "target_function_counts": dict(test_counts), "candidate_function_counts": dict(candidate_counts),
        "type_recall": type_recall, "count_recall": count_recall, "function_share_similarity": share_similarity,
        "fop_function_similarity": fop_function_similarity, "target_function_areas": test_function_areas,
        "candidate_function_areas": candidate_function_areas,
    }


def make_mapping(test: dict[str, Any], candidate: dict[str, Any], area_half_ratio: float, target_area_scale: float) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    mapping: list[dict[str, Any]] = [{
        "test_node_id": test["fop"], "candidate_node_id": candidate["fop"], "function": "FOP", "is_fop": True,
        "node_score": 1.0, "direction": None, "fop_adjacency": 1.0, "neighborhood": 1.0, "depth": 1.0, "area": 1.0,
        "test_area": test["nodes"][test["fop"]]["area"], "candidate_area": candidate["nodes"][candidate["fop"]]["area"],
        "test_area_share": None, "candidate_area_share": None, "test_depth": 0, "candidate_depth": 0,
        "test_quadrant": None, "candidate_quadrant": None,
    }]
    matched_candidate: set[str] = {candidate["fop"]}
    by_function_test: dict[str, list[str]] = defaultdict(list)
    by_function_candidate: dict[str, list[str]] = defaultdict(list)
    for node_id in test["non_fop"]:
        by_function_test[test["nodes"][node_id]["function"]].append(node_id)
    for node_id in candidate["non_fop"]:
        by_function_candidate[candidate["nodes"][node_id]["function"]].append(node_id)
    for function in sorted(by_function_test):
        test_ids = sorted(by_function_test[function], key=natural_key)
        candidate_ids = sorted(by_function_candidate.get(function, []), key=natural_key)
        if candidate_ids:
            costs = np.zeros((len(test_ids), len(candidate_ids)), dtype=float)
            components: list[list[dict[str, float | None]]] = []
            for row_index, test_id in enumerate(test_ids):
                component_row = []
                for col_index, candidate_id in enumerate(candidate_ids):
                    values = pair_components(test, candidate, test_id, candidate_id, area_half_ratio, target_area_scale)
                    component_row.append(values)
                    costs[row_index, col_index] = 1.0 - float(values["node_score"]) + col_index * 1e-9
                components.append(component_row)
            row_ids, col_ids = linear_sum_assignment(costs)
            assigned = {int(row): int(col) for row, col in zip(row_ids, col_ids)}
        else:
            components, assigned = [], {}
        for row_index, test_id in enumerate(test_ids):
            if row_index in assigned:
                col_index = assigned[row_index]
                candidate_id = candidate_ids[col_index]
                values = dict(components[row_index][col_index])
                values.update({
                    "test_node_id": test_id, "candidate_node_id": candidate_id, "function": function, "is_fop": False,
                    "test_area": test["nodes"][test_id]["area"], "candidate_area": candidate["nodes"][candidate_id]["area"],
                    "test_area_share": test["nodes"][test_id]["area_share"], "candidate_area_share": candidate["nodes"][candidate_id]["area_share"],
                    "test_depth": test["depth"][test_id], "candidate_depth": candidate["depth"][candidate_id],
                    "test_quadrant": test["nodes"][test_id]["quadrant"], "candidate_quadrant": candidate["nodes"][candidate_id]["quadrant"],
                })
                mapping.append(values)
                matched_candidate.add(candidate_id)
            else:
                mapping.append({
                    "test_node_id": test_id, "candidate_node_id": None, "function": function, "is_fop": False,
                    "node_score": 0.0, "direction": 0.0 if test["nodes"][test_id]["quadrant"] is not None else None,
                    "fop_adjacency": 0.0, "neighborhood": 0.0, "depth": 0.0, "area": 0.0,
                    "test_area": test["nodes"][test_id]["area"], "candidate_area": None,
                    "test_area_share": test["nodes"][test_id]["area_share"], "candidate_area_share": None,
                    "test_depth": test["depth"][test_id], "candidate_depth": None,
                    "test_quadrant": test["nodes"][test_id]["quadrant"], "candidate_quadrant": None,
                })
    unmatched = [row["test_node_id"] for row in mapping if not row["is_fop"] and row["candidate_node_id"] is None]
    extras = sorted(set(candidate["non_fop"]) - matched_candidate, key=natural_key)
    return mapping, unmatched, extras


def topology_score(test: dict[str, Any], candidate: dict[str, Any], mapping: list[dict[str, Any]]) -> tuple[float, dict[str, float]]:
    rows = [row for row in mapping if not row["is_fop"]]
    fop = float(np.mean([float(row["fop_adjacency"]) for row in rows])) if rows else 1.0
    neighborhood = float(np.mean([float(row["neighborhood"]) for row in rows])) if rows else 1.0
    reverse = {str(row["candidate_node_id"]): str(row["test_node_id"]) for row in rows if row["candidate_node_id"] is not None}
    projected_edges: set[tuple[str, str]] = set()
    for left, right in candidate["local_edges"]:
        if left in reverse and right in reverse:
            projected_edges.add(tuple(sorted((reverse[left], reverse[right]), key=natural_key)))
    target_edges = set(test["local_edges"])
    if not target_edges and not projected_edges:
        local_f1 = 1.0
    elif not target_edges or not projected_edges:
        local_f1 = 0.0
    else:
        common = len(target_edges & projected_edges)
        local_f1 = 2.0 * common / (len(target_edges) + len(projected_edges))
    test_metrics, candidate_metrics = test["structural_metrics"], candidate["structural_metrics"]
    fop_function_signature = count_distribution_similarity(test_metrics["fop_function_counts"], candidate_metrics["fop_function_counts"])
    local_function_signature = counter_jaccard(Counter(test_metrics["local_function_pairs"]), Counter(candidate_metrics["local_function_pairs"]))
    depth_function_signature = count_distribution_similarity(test_metrics["depth_function_counts"], candidate_metrics["depth_function_counts"])
    degree_distribution_similarity = count_distribution_similarity(test_metrics["degree_counts"], candidate_metrics["degree_counts"])
    if target_edges:
        score = (
            0.28 * fop + 0.24 * local_f1 + 0.12 * neighborhood + 0.12 * fop_function_signature
            + 0.12 * local_function_signature + 0.07 * depth_function_signature + 0.05 * degree_distribution_similarity
        )
    else:
        score = (
            0.42 * fop + 0.12 * local_f1 + 0.12 * neighborhood + 0.16 * fop_function_signature
            + 0.06 * local_function_signature + 0.07 * depth_function_signature + 0.05 * degree_distribution_similarity
        )
    return score, {
        "fop_adjacency_match": fop,
        "local_edge_f1": local_f1,
        "local_neighborhood_match": neighborhood,
        "fop_function_signature": fop_function_signature,
        "local_function_pair_signature": local_function_signature,
        "depth_function_signature": depth_function_signature,
        "degree_distribution_similarity": degree_distribution_similarity,
        "target_local_edge_count": float(len(target_edges)),
        "projected_candidate_local_edge_count": float(len(projected_edges)),
    }


def area_score(test: dict[str, Any], candidate: dict[str, Any], mapping: list[dict[str, Any]], area_half_ratio: float, target_area_scale: float) -> tuple[float, dict[str, float]]:
    rows = [row for row in mapping if not row["is_fop"]]
    node_area = float(np.mean([float(row["area"]) for row in rows])) if rows else 1.0
    functions = sorted({test["nodes"][node_id]["function"] for node_id in test["non_fop"]})
    functional_scores, functional_weights = [], []
    for function in functions:
        test_total = sum((test["nodes"][node_id]["area"] or 0.0) * target_area_scale for node_id in test["non_fop"] if test["nodes"][node_id]["function"] == function)
        candidate_total = sum(candidate["nodes"][node_id]["area"] or 0.0 for node_id in candidate["non_fop"] if candidate["nodes"][node_id]["function"] == function)
        functional_scores.append(ratio_similarity(test_total, candidate_total, area_half_ratio))
        functional_weights.append(max(test_total, 1.0))
    function_total = float(np.average(functional_scores, weights=functional_weights)) if functional_scores else 1.0
    test_total = sum((test["nodes"][node_id]["area"] or 0.0) * target_area_scale for node_id in test["non_fop"])
    candidate_total = sum(candidate["nodes"][node_id]["area"] or 0.0 for node_id in candidate["non_fop"])
    related_total = ratio_similarity(test_total, candidate_total, area_half_ratio)
    fop_area = ratio_similarity((test["nodes"][test["fop"]]["area"] or 0.0) * target_area_scale, candidate["nodes"][candidate["fop"]]["area"], area_half_ratio)
    return 0.5 * node_area + 0.3 * function_total + 0.1 * related_total + 0.1 * fop_area, {
        "node_area_match": node_area, "function_total_area_match": function_total,
        "related_total_area_match": related_total, "fop_area_match": fop_area,
    }


def global_score(test: dict[str, Any], candidate: dict[str, Any]) -> tuple[float, dict[str, float]]:
    test_metrics, candidate_metrics = test["structural_metrics"], candidate["structural_metrics"]
    parts = {
        "node_count_match": ratio_similarity(float(test_metrics["node_count"]), float(candidate_metrics["node_count"])),
        "edge_count_match": ratio_similarity(float(test_metrics["edge_count"]), float(candidate_metrics["edge_count"])),
        "fop_degree_match": ratio_similarity(float(test_metrics["fop_degree"]), float(candidate_metrics["fop_degree"])),
        "local_edge_count_match": ratio_similarity(float(test_metrics["local_edge_count"]), float(candidate_metrics["local_edge_count"])),
        "mean_degree_match": ratio_similarity(max(test_metrics["mean_degree"], 1e-6), max(candidate_metrics["mean_degree"], 1e-6)),
        "density_match": ratio_similarity(max(test_metrics["density"], 1e-6), max(candidate_metrics["density"], 1e-6)),
        "depth_profile_match": count_distribution_similarity(test_metrics["depth_counts"], candidate_metrics["depth_counts"]),
        "function_entropy_match": ratio_similarity(max(test_metrics["function_entropy"], 1e-6), max(candidate_metrics["function_entropy"], 1e-6)),
    }
    weights = [0.18, 0.10, 0.15, 0.10, 0.10, 0.10, 0.17, 0.10]
    return float(np.average(list(parts.values()), weights=weights)), parts


def score_candidate(
    test: dict[str, Any], candidate: dict[str, Any], boundary_details: dict[str, Any], area_half_ratio: float, target_area_scale: float
) -> dict[str, Any]:
    mapping, unmatched, extras = make_mapping(test, candidate, area_half_ratio, target_area_scale)
    function, function_details = function_score(test, candidate)
    topology, topology_details = topology_score(test, candidate, mapping)
    area, area_details = area_score(test, candidate, mapping, area_half_ratio, target_area_scale)
    global_stat, global_details = global_score(test, candidate)
    mapped = [row for row in mapping if not row["is_fop"]]
    direction_rows = [row for row in mapped if row["direction"] is not None]
    direction = float(np.mean([float(row["direction"]) for row in direction_rows])) if direction_rows else None
    depth_rows = [row for row in mapped if test["depth"][row["test_node_id"]] is not None]
    depth = float(np.mean([float(row["depth"]) for row in depth_rows])) if depth_rows else None
    dimensions: dict[str, float | None] = {
        "boundary": float(boundary_details["boundary_score"]), "direction": direction, "function": function, "topology": topology,
        "depth": depth, "area": area, "global": global_stat,
    }
    available = [key for key in DIMENSION_ORDER if dimensions[key] is not None]
    total_weight = sum(DIMENSION_WEIGHTS[key] for key in available)
    final_weights = {key: DIMENSION_WEIGHTS[key] / total_weight for key in available}
    overall = sum(float(dimensions[key]) * final_weights[key] for key in available)
    internal_dimensions = [key for key in available if key != "boundary"]
    internal_weight_total = sum(DIMENSION_WEIGHTS[key] for key in internal_dimensions)
    internal_logic = sum(float(dimensions[key]) * DIMENSION_WEIGHTS[key] / internal_weight_total for key in internal_dimensions)
    return {
        "candidate_id": candidate["directory"].name,
        "candidate_directory": str(candidate["directory"]),
        "overall": overall,
        "internal_logic_score": internal_logic,
        "dimensions": dimensions,
        "boundary_details": boundary_details,
        "available_dimensions": available,
        "final_weights": final_weights,
        "node_mapping_records": mapping,
        "unmatched_test_nodes": unmatched,
        "candidate_extra_nodes": extras,
        "candidate_structural_metrics": candidate["structural_metrics"],
        "function_details": function_details,
        "topology_details": topology_details,
        "area_details": area_details,
        "global_details": global_details,
        "candidate_quality": candidate["quality"],
    }


def priority_key(result: dict[str, Any], bin_width: float) -> tuple[Any, ...]:
    bins: dict[str, int] = {}
    items: list[Any] = []
    for dimension in result["available_dimensions"]:
        score = float(result["dimensions"][dimension])
        score_bin = int(math.floor(score / bin_width + 1e-10))
        bins[dimension] = score_bin
        items.append(-score_bin)
    result["priority_bins"] = bins
    return (*items, -float(result["overall"]), natural_key(result["candidate_id"]))


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for record in records:
            dimensions = record["dimensions"]
            boundary = record["boundary_details"]
            row = {
                "排名": record["rank"], "候选案例编号": record["candidate_id"], "综合相似度": f"{record['overall']:.6f}",
                "外形边界相似度": f"{dimensions['boundary']:.6f}",
                "边界掩膜IoU": f"{boundary['mask_iou']:.6f}", "边界Dice系数": f"{boundary['mask_dice']:.6f}",
                "边界轮廓相似度": f"{boundary['contour_similarity']:.6f}",
                "边界径向相似度": f"{boundary['radial_similarity']:.6f}",
                "边界几何相似度": f"{boundary['geometry_similarity']:.6f}",
                "内部逻辑相似度": f"{record['internal_logic_score']:.6f}",
                "方向相似度": "" if dimensions["direction"] is None else f"{dimensions['direction']:.6f}",
                "功能区相似度": f"{dimensions['function']:.6f}", "拓扑相似度": f"{dimensions['topology']:.6f}",
                "FOP层级相似度": "" if dimensions["depth"] is None else f"{dimensions['depth']:.6f}",
                "面积相似度": f"{dimensions['area']:.6f}", "全局统计相似度": f"{dimensions['global']:.6f}",
                "未匹配目标节点": len(record["unmatched_test_nodes"]),
                "候选额外节点": len(record["candidate_extra_nodes"]),
                "严格排序分箱": json.dumps(record["priority_bins"], ensure_ascii=False, separators=(",", ":")),
            }
            writer.writerow(row)


def write_audit_tables(layout: ResultLayout, test: dict[str, Any], target_boundary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    """Write tabular evidence for external shape and internal topology comparisons."""
    target_shape = target_boundary["metrics"]
    boundary_rows: list[dict[str, Any]] = []
    structure_rows: list[dict[str, Any]] = []
    topology_rows: list[dict[str, Any]] = []
    mapping_rows: list[dict[str, Any]] = []
    function_rows: list[dict[str, Any]] = []
    target_function_counts = Counter(test["structural_metrics"]["function_counts"])
    target_function_areas = {
        function: sum(test["nodes"][node_id]["area"] or 0.0 for node_id in test["non_fop"] if test["nodes"][node_id]["function"] == function)
        for function in target_function_counts
    }
    for result in results:
        candidate_id, rank = result["candidate_id"], result["rank"]
        boundary = result["boundary_details"]
        boundary_rows.append({
            "排名": rank, "候选案例编号": candidate_id, "外形边界相似度": result["dimensions"]["boundary"],
            "边界掩膜IoU": boundary["mask_iou"], "边界Dice系数": boundary["mask_dice"],
            "边界轮廓相似度": boundary["contour_similarity"], "边界径向相似度": boundary["radial_similarity"],
            "边界几何相似度": boundary["geometry_similarity"], "边界最弱证据门控": boundary["confidence_gate"], "最优边界配准": boundary["best_alignment"],
            "目标长宽比": target_shape["bbox_aspect_ratio"], "候选长宽比": result["candidate_boundary_metrics"]["bbox_aspect_ratio"],
            "目标紧致度": target_shape["compactness"], "候选紧致度": result["candidate_boundary_metrics"]["compactness"],
            "目标凸实度": target_shape["solidity"], "候选凸实度": result["candidate_boundary_metrics"]["solidity"],
            "目标外形填充率": target_shape["extent"], "候选外形填充率": result["candidate_boundary_metrics"]["extent"],
            "目标近似角点数": target_shape["approx_corner_count"], "候选近似角点数": result["candidate_boundary_metrics"]["approx_corner_count"],
        })
        metrics = result["candidate_structural_metrics"]
        structure_rows.append({
            "排名": rank, "候选案例编号": candidate_id, "综合相似度": result["overall"], "内部逻辑相似度": result["internal_logic_score"],
            "目标节点数": test["structural_metrics"]["node_count"], "候选节点数": metrics["node_count"],
            "目标边数": test["structural_metrics"]["edge_count"], "候选边数": metrics["edge_count"],
            "目标FOP度": test["structural_metrics"]["fop_degree"], "候选FOP度": metrics["fop_degree"],
            "目标局部边数": test["structural_metrics"]["local_edge_count"], "候选局部边数": metrics["local_edge_count"],
            "目标平均度": test["structural_metrics"]["mean_degree"], "候选平均度": metrics["mean_degree"],
            "目标图密度": test["structural_metrics"]["density"], "候选图密度": metrics["density"],
            "目标平均层级": test["structural_metrics"]["mean_depth"], "候选平均层级": metrics["mean_depth"],
            "目标功能熵": test["structural_metrics"]["function_entropy"], "候选功能熵": metrics["function_entropy"],
            **result["global_details"],
        })
        topology_rows.append({"排名": rank, "候选案例编号": candidate_id, "拓扑相似度": result["dimensions"]["topology"], **result["topology_details"]})
        candidate_counts = Counter(result["function_details"]["candidate_function_counts"])
        for function in sorted(set(target_function_counts) | set(candidate_counts)):
            function_rows.append({
                "排名": rank, "候选案例编号": candidate_id, "功能区": function,
                "目标节点数": target_function_counts[function], "候选节点数": candidate_counts[function],
                "节点数量覆盖率": min(target_function_counts[function], candidate_counts[function]) / target_function_counts[function] if target_function_counts[function] else 0.0,
                "目标功能区面积": target_function_areas.get(function, 0.0),
                "候选功能区面积": result["function_details"]["candidate_function_areas"].get(function, 0.0),
                "功能类型召回率": result["function_details"]["type_recall"],
                "功能比例相似度": result["function_details"]["function_share_similarity"],
                "FOP功能构成相似度": result["function_details"]["fop_function_similarity"],
            })
        for mapping in result["node_mapping_records"]:
            test_id = str(mapping["test_node_id"])
            candidate_id_value = mapping["candidate_node_id"]
            mapping_rows.append({
                "排名": rank, "候选案例编号": candidate_id, **mapping,
                "目标功能区面积": test["nodes"][test_id]["area"], "目标FOP层级": test["depth"][test_id],
                "目标是否FOP邻接": test["fop_adjacent"][test_id], "候选节点状态": "未匹配" if candidate_id_value is None else "已匹配",
            })
    pd.DataFrame(boundary_rows).to_csv(layout.match_data / "外形边界特征对比.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(structure_rows).to_csv(layout.match_data / "场馆结构对比表.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(topology_rows).to_csv(layout.match_data / "拓扑结构对比明细.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(function_rows).to_csv(layout.match_data / "功能区覆盖对比表.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mapping_rows).to_csv(layout.match_data / "节点映射明细.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{
        "排名": result["rank"], "候选案例编号": result["candidate_id"], "综合相似度": result["overall"],
        "外形边界相似度": result["dimensions"]["boundary"], "内部逻辑相似度": result["internal_logic_score"],
        "方向相似度": result["dimensions"]["direction"], "功能区相似度": result["dimensions"]["function"],
        "拓扑相似度": result["dimensions"]["topology"], "FOP层级相似度": result["dimensions"]["depth"],
        "面积相似度": result["dimensions"]["area"], "全局统计相似度": result["dimensions"]["global"],
        "未匹配目标节点": len(result["unmatched_test_nodes"]), "候选额外节点": len(result["candidate_extra_nodes"]),
    } for result in results[:20]]).to_csv(layout.match_data / "Top20_多维对比表.csv", index=False, encoding="utf-8-sig")
    baseline = {"目标外形边界特征": target_shape, "目标拓扑结构特征": test["structural_metrics"], "目标数据质量": test["quality"]}
    (layout.match_data / "目标案例基准特征.json").write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="严格场馆拓扑部分图匹配")
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True, help="日期或批次结果根目录；自动在其下创建目标案例名目录")
    parser.add_argument("--task-name", default="场馆拓扑相似度匹配")
    parser.add_argument("--area-half-ratio", type=float, default=3.0)
    parser.add_argument("--target-area-scale", type=float, default=1.0)
    parser.add_argument("--bin-width", type=float, default=0.02)
    args = parser.parse_args()
    if args.area_half_ratio <= 1 or args.target_area_scale <= 0 or not 0 < args.bin_width <= 1:
        raise ValueError("面积容忍度必须大于 1，面积尺度和分箱宽度必须为正")
    planned_layout = ResultLayout(args.output_root / args.target_dir.name)
    if planned_layout.case_dir.exists() and any(planned_layout.case_dir.iterdir()):
        raise FileExistsError(f"目标案例结果目录已存在且非空，为避免覆盖已停止：{planned_layout.case_dir}")
    test = graph_from_directory(args.target_dir)
    target_image = args.target_dir / "origin.png"
    if not target_image.is_file():
        raise FileNotFoundError(f"目标案例缺少外形边界来源图 origin.png：{target_image}")
    target_boundary = extract_outer_boundary(target_image)
    candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
    skipped: list[dict[str, str]] = []
    manifest: dict[str, str] = {}
    for source in (args.target_dir / "nodes_good.csv", args.target_dir / "edges_good.csv", target_image):
        manifest[str(source)] = hash_file(source)
    for directory in sorted(args.candidate_root.iterdir(), key=lambda path: natural_key(path.name)):
        if not directory.is_dir():
            continue
        if not (directory / "nodes_good.csv").is_file() or not (directory / "edges_good.csv").is_file():
            skipped.append({"candidate": directory.name, "reason": "缺少 nodes_good.csv 或 edges_good.csv"})
            continue
        candidate_image = directory / "origin.png"
        if not candidate_image.is_file():
            skipped.append({"candidate": directory.name, "reason": "缺少外形边界来源图 origin.png"})
            continue
        try:
            candidate = graph_from_directory(directory)
            candidate_boundary = extract_outer_boundary(candidate_image)
            candidates.append((candidate, candidate_boundary))
            manifest[str(directory / "nodes_good.csv")] = hash_file(directory / "nodes_good.csv")
            manifest[str(directory / "edges_good.csv")] = hash_file(directory / "edges_good.csv")
            manifest[str(candidate_image)] = hash_file(candidate_image)
        except (ValueError, OSError, pd.errors.ParserError) as exc:
            skipped.append({"candidate": directory.name, "reason": str(exc)})
    if not candidates:
        raise RuntimeError("没有通过严格输入校验的候选案例")
    results = []
    for candidate, candidate_boundary in candidates:
        boundary_details = compare_outer_boundaries(target_boundary, candidate_boundary)
        result = score_candidate(test, candidate, boundary_details, args.area_half_ratio, args.target_area_scale)
        result["candidate_boundary_metrics"] = candidate_boundary["metrics"]
        results.append(result)
    results.sort(key=lambda item: priority_key(item, args.bin_width))
    for index, result in enumerate(results, 1):
        result["rank"] = index
    layout = new_layout(args.output_root, args.target_dir)
    write_csv(layout.match_data / "all_results.csv", results)
    write_csv(layout.match_data / "top20_results.csv", results[:20])
    write_csv(layout.match_data / "top10_results.csv", results[:10])
    write_audit_tables(layout, test, target_boundary, results)
    payload = {
        "task": args.task_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "case_directory": str(layout.case_dir),
        "target_directory": str(args.target_dir),
        "candidate_root": str(args.candidate_root),
        "method": {
            "matching": "outer-boundary extraction and shape-only comparison first; then same-function Hungarian one-to-one partial graph matching with FOP 0 mapped only to FOP 0",
            "boundary_method": "largest external contour only; best quarter-turn/mirror mask alignment; mask IoU, contour distance, radial signature and geometric descriptors; colours, labels and interior texture excluded",
            "dimension_weights_default": DIMENSION_WEIGHTS,
            "node_pair_weights_default": NODE_PAIR_WEIGHTS,
            "area_half_ratio": args.area_half_ratio,
            "target_area_scale": args.target_area_scale,
            "strict_priority_order": DIMENSION_ORDER,
            "strict_priority_bin_width": args.bin_width,
            "direction_dimension_status": "available" if test["quality"]["direction_node_count"] else "unavailable; removed and remaining weights renormalized",
        },
        "target_quality": test["quality"],
        "target_boundary_metrics": target_boundary["metrics"],
        "skipped_entries": skipped,
        "input_manifest": manifest,
        "results": results,
    }
    (layout.match_data / "full_match_details.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] 严格图匹配完成：有效候选 {len(results)}，跳过 {len(skipped)}，输出 {layout.case_dir}")


if __name__ == "__main__":
    main()
