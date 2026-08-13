#!/usr/bin/env python3
"""Run taskbook-led five-dimensional venue precedent matching."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

import run_topology_match as gm
from result_layout import new_layout


DIMS = ["area", "function", "topology", "depth", "global"]
LABELS = {
    "area": "面积规模",
    "function": "功能构成",
    "topology": "拓扑关系",
    "depth": "FOP层级",
    "global": "全局结构",
}
DEFAULT_WEIGHTS = {"area": 0.35, "function": 0.28, "topology": 0.23, "depth": 0.09, "global": 0.05}
DEFAULT_THRESHOLDS = {
    "focus": {"req": 0.86, "relation": 0.80, "area": 0.58, "overall": 0.68},
    "conditional": {"req": 0.72, "relation": 0.62, "overall": 0.56},
    "local": {"req": 0.55, "overall": 0.44},
}


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def serializable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [serializable(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def validate_profile(profile: dict[str, Any]) -> None:
    required = {"profile_version", "project", "semantics", "required_functions", "critical_root_relations", "flow_depth_requirements"}
    missing = required - profile.keys()
    if missing:
        raise ValueError(f"任务书画像缺少字段：{', '.join(sorted(missing))}")
    weights = profile.get("weights", DEFAULT_WEIGHTS)
    if set(weights) != set(DIMS):
        raise ValueError(f"weights 必须且只能包含：{', '.join(DIMS)}")
    if any(safe_float(weights[key], -1.0) <= 0 for key in DIMS):
        raise ValueError("五维权重必须为正数")
    if not math.isclose(sum(safe_float(weights[key]) for key in DIMS), 1.0, abs_tol=1e-8):
        raise ValueError("五维权重之和必须为1")
    semantics = profile["semantics"]
    if semantics.get("compare_root_area") and semantics.get("target_root_semantics") != semantics.get("candidate_root_semantics"):
        raise ValueError("根节点语义不一致时禁止 compare_root_area=true")
    for group, count_key in (
        ("required_functions", "min_nodes"),
        ("critical_root_relations", "min_direct"),
        ("flow_depth_requirements", "max_depth"),
    ):
        for function, spec in profile.get(group, {}).items():
            if not isinstance(spec, dict) or safe_float(spec.get(count_key), -1) < 0 or safe_float(spec.get("weight"), 0) <= 0:
                raise ValueError(f"{group}.{function} 缺少有效 {count_key}/weight")


def function_counts(graph: dict[str, Any]) -> Counter[str]:
    return Counter(graph["nodes"][node_id]["function"] for node_id in graph["non_fop"])


def function_areas(graph: dict[str, Any]) -> dict[str, float]:
    result: dict[str, float] = {}
    for node_id in graph["non_fop"]:
        node = graph["nodes"][node_id]
        result[node["function"]] = result.get(node["function"], 0.0) + safe_float(node.get("area"))
    return result


def requirement_score(counts: Counter[str], specs: dict[str, dict[str, Any]], count_key: str) -> tuple[float, dict[str, float]]:
    details: dict[str, float] = {}
    weighted_sum = 0.0
    weight_sum = 0.0
    for function, spec in specs.items():
        need = max(safe_float(spec.get(count_key)), 1.0)
        weight = safe_float(spec.get("weight"))
        value = min(safe_float(counts.get(function, 0)) / need, 1.0)
        details[function] = value
        weighted_sum += value * weight
        weight_sum += weight
    return (weighted_sum / weight_sum if weight_sum else 0.0), details


def direct_function_counts(graph: dict[str, Any]) -> Counter[str]:
    return Counter(graph["nodes"][node_id]["function"] for node_id in graph["fop_adjacent"] if node_id in graph["nodes"])


def minimum_depths(graph: dict[str, Any]) -> dict[str, int]:
    result: dict[str, int] = {}
    for node_id in graph["non_fop"]:
        depth = graph["depth"].get(node_id)
        if depth is None:
            continue
        function = graph["nodes"][node_id]["function"]
        result[function] = min(result.get(function, int(depth)), int(depth))
    return result


def flow_score(graph: dict[str, Any], specs: dict[str, dict[str, Any]]) -> tuple[float, dict[str, float]]:
    depths = minimum_depths(graph)
    details: dict[str, float] = {}
    weighted_sum = 0.0
    weight_sum = 0.0
    for function, spec in specs.items():
        desired = max(0, int(safe_float(spec.get("max_depth"))))
        weight = safe_float(spec.get("weight"))
        actual = depths.get(function)
        if actual is None:
            value = 0.0
        elif actual <= desired:
            value = 1.0
        else:
            value = math.exp(-0.75 * (actual - desired))
        details[function] = value
        weighted_sum += value * weight
        weight_sum += weight
    return (weighted_sum / weight_sum if weight_sum else 0.0), details


def share_similarity(target_areas: dict[str, float], candidate_areas: dict[str, float]) -> float:
    functions = [function for function, area in target_areas.items() if area > 0]
    target_total = sum(target_areas[function] for function in functions)
    candidate_total = sum(candidate_areas.get(function, 0.0) for function in functions)
    if target_total <= 0 or candidate_total <= 0:
        return 0.0
    distance = sum(abs(target_areas[function] / target_total - candidate_areas.get(function, 0.0) / candidate_total) for function in functions)
    return max(0.0, 1.0 - 0.5 * distance)


def root_area(graph: dict[str, Any]) -> float:
    return safe_float(graph["nodes"][graph["fop"]].get("area"))


def area_evidence(target: dict[str, Any], candidate: dict[str, Any], raw: dict[str, Any], profile: dict[str, Any]) -> dict[str, float | bool]:
    target_areas = function_areas(target)
    candidate_areas = function_areas(candidate)
    common = [function for function, area in target_areas.items() if area > 0]
    half_ratio = safe_float(profile.get("area", {}).get("half_ratio"), 1.5)
    target_scale = safe_float(profile.get("area", {}).get("target_area_scale"), 1.0)
    if common:
        weights = np.array([math.sqrt(target_areas[function] * target_scale) for function in common], dtype=float)
        scores = np.array([
            gm.ratio_similarity(target_areas[function] * target_scale, candidate_areas.get(function, 0.0), half_ratio)
            for function in common
        ], dtype=float)
        function_absolute = float(np.average(scores, weights=weights))
    else:
        function_absolute = 0.0
    target_total = sum(target_areas.values()) * target_scale
    candidate_total = sum(candidate_areas.get(function, 0.0) for function in common)
    related_total = gm.ratio_similarity(target_total, candidate_total, half_ratio)
    share = share_similarity({key: value * target_scale for key, value in target_areas.items()}, candidate_areas)
    compare_root = bool(profile["semantics"].get("compare_root_area", False))
    root_score = gm.ratio_similarity(root_area(target) * target_scale, root_area(candidate), half_ratio) if compare_root else 0.0
    if compare_root:
        score = 0.55 * function_absolute + 0.25 * related_total + 0.10 * share + 0.10 * root_score
    else:
        score = 0.60 * function_absolute + 0.30 * related_total + 0.10 * share
    return {
        "score": score,
        "function_abs": function_absolute,
        "related_total": related_total,
        "share": share,
        "root_area_score": root_score,
        "target_nonfop_total": target_total,
        "candidate_related_total": candidate_total,
        "ratio": candidate_total / target_total if target_total > 0 else math.nan,
        "raw_gm_area": safe_float(raw["dimensions"].get("area")),
        "fop_area_excluded": not compare_root,
    }


def operation_completeness(counts: Counter[str], profile: dict[str, Any]) -> float:
    functions = profile.get("operation_functions") or [
        "Spectator", "VIP", "Security", "Horizontal Circulation", "Ancillary", "Commercial", "Venue Operations"
    ]
    if not functions:
        return 0.0
    presence = sum(1.0 for function in functions if counts.get(function, 0) > 0) / len(functions)
    diversity = min(len([function for function, count in counts.items() if count > 0]) / 10.0, 1.0)
    return 0.75 * presence + 0.25 * diversity


def feasibility(result: dict[str, Any], profile: dict[str, Any]) -> str:
    thresholds = profile.get("feasibility_thresholds", DEFAULT_THRESHOLDS)
    focus = thresholds["focus"]
    conditional = thresholds["conditional"]
    local = thresholds["local"]
    if result["req_score"] >= focus["req"] and result["relation_score"] >= focus["relation"] and result["area"]["score"] >= focus["area"] and result["overall"] >= focus["overall"]:
        return "可作为重点原型"
    if result["req_score"] >= conditional["req"] and result["relation_score"] >= conditional["relation"] and result["overall"] >= conditional["overall"]:
        return "条件式原型"
    if result["req_score"] >= local["req"] and result["overall"] >= local["overall"]:
        return "局部组织参考"
    return "不建议直接原型化"


def score_candidate(target: dict[str, Any], candidate: dict[str, Any], profile: dict[str, Any], weights: dict[str, float]) -> dict[str, Any]:
    half_ratio = safe_float(profile.get("area", {}).get("half_ratio"), 1.5)
    target_scale = safe_float(profile.get("area", {}).get("target_area_scale"), 1.0)
    raw = gm.score_candidate(target, candidate, {"boundary_score": 0.0}, half_ratio, target_scale)
    raw["dimensions"]["boundary"] = None
    counts = function_counts(candidate)
    req_score, req_details = requirement_score(counts, profile["required_functions"], "min_nodes")
    relation_counts = direct_function_counts(candidate)
    relation_score, relation_details = requirement_score(relation_counts, profile["critical_root_relations"], "min_direct")
    circulation_score, circulation_details = flow_score(candidate, profile["flow_depth_requirements"])
    area = area_evidence(target, candidate, raw, profile)
    operation_score = operation_completeness(counts, profile)
    enhanced = {
        "area": safe_float(area["score"]),
        "function": 0.60 * safe_float(raw["dimensions"].get("function")) + 0.40 * req_score,
        "topology": 0.55 * safe_float(raw["dimensions"].get("topology")) + 0.45 * relation_score,
        "depth": 0.60 * safe_float(raw["dimensions"].get("depth")) + 0.40 * circulation_score,
        "global": 0.60 * safe_float(raw["dimensions"].get("global")) + 0.40 * operation_score,
    }
    area_gate = 0.82 + 0.18 * math.sqrt(max(0.0, min(1.0, safe_float(area["related_total"]))))
    contributions = {key: enhanced[key] * weights[key] * area_gate for key in DIMS}
    overall = sum(contributions.values())
    taskbook_score = 0.23 * req_score + 0.25 * relation_score + 0.15 * circulation_score + 0.12 * operation_score + 0.25 * safe_float(area["score"])
    ordered = sorted(DIMS, key=lambda key: contributions[key], reverse=True)
    strong_class = (
        f"{LABELS[ordered[0]]}-{LABELS[ordered[1]]}协同型"
        if contributions[ordered[0]] - contributions[ordered[1]] < 0.025
        else f"{LABELS[ordered[0]]}主导型"
    )
    result = {
        "candidate_id": candidate["directory"].name,
        "candidate_directory": str(candidate["directory"]),
        "origin": str(candidate["directory"] / "origin.png"),
        "overall": overall,
        "taskbook_score": taskbook_score,
        "enhanced": enhanced,
        "contributions": contributions,
        "strong_class": strong_class,
        "req_score": req_score,
        "req_details": req_details,
        "relation_score": relation_score,
        "relation_details": relation_details,
        "circulation_score": circulation_score,
        "circulation_details": circulation_details,
        "operation_score": operation_score,
        "area_gate": area_gate,
        "area": area,
        "raw": raw,
        "candidate_counts": dict(counts),
        "candidate_metrics": candidate["structural_metrics"],
        "candidate_quality": candidate["quality"],
    }
    result["feasibility"] = feasibility(result, profile)
    return result


def rank_results(results: list[dict[str, Any]]) -> None:
    results.sort(key=lambda result: (-result["overall"], -result["taskbook_score"], gm.natural_key(result["candidate_id"])))
    for rank, result in enumerate(results, 1):
        result["rank"] = rank


def perturbation_stability(results: list[dict[str, Any]], weights: dict[str, float], seed: int, samples: int) -> None:
    generator = np.random.default_rng(seed)
    base = np.array([weights[key] for key in DIMS], dtype=float)
    matrix = np.array([[result["enhanced"][key] * result["area_gate"] for key in DIMS] for result in results], dtype=float)
    ranks = np.empty((samples, len(results)), dtype=np.int32)
    for sample in range(samples):
        trial = base * np.exp(generator.normal(0.0, 0.18, size=len(DIMS)))
        trial /= trial.sum()
        scores = matrix @ trial
        order = np.argsort(-scores, kind="stable")
        ranking = np.empty(len(results), dtype=np.int32)
        ranking[order] = np.arange(1, len(results) + 1)
        ranks[sample] = ranking
    for index, result in enumerate(results):
        values = ranks[:, index]
        result["stability"] = {
            "median": float(np.median(values)),
            "p05": int(np.quantile(values, 0.05, method="nearest")),
            "p95": int(np.quantile(values, 0.95, method="nearest")),
            "top15_probability": float(np.mean(values <= 15)),
            "top3_probability": float(np.mean(values <= 3)),
        }


def scenario_rankings(top15: list[dict[str, Any]], weights: dict[str, float]) -> dict[str, Any]:
    scenarios: dict[str, Any] = {}
    for letter, focus in zip("ABCDE", DIMS):
        remainder = 1.0 - weights[focus]
        scenario_weights = {key: (0.55 if key == focus else 0.45 * weights[key] / remainder) for key in DIMS}
        ranked = sorted(
            top15,
            key=lambda result: (
                -sum(result["enhanced"][key] * scenario_weights[key] * result["area_gate"] for key in DIMS),
                gm.natural_key(result["candidate_id"]),
            ),
        )
        scenarios[letter] = {
            "focus": focus,
            "weights": scenario_weights,
            "items": [
                {
                    "rank": rank,
                    "candidate_id": result["candidate_id"],
                    "score": sum(result["enhanced"][key] * scenario_weights[key] * result["area_gate"] for key in DIMS),
                }
                for rank, result in enumerate(ranked, 1)
            ],
        }
    return scenarios


def compact_result(result: dict[str, Any]) -> dict[str, Any]:
    raw = result["raw"]
    return {
        key: serializable(result[key])
        for key in (
            "rank", "candidate_id", "candidate_directory", "origin", "overall", "taskbook_score", "enhanced",
            "contributions", "strong_class", "feasibility", "req_score", "req_details", "relation_score",
            "relation_details", "circulation_score", "circulation_details", "operation_score", "area_gate", "area",
            "candidate_counts", "candidate_metrics", "candidate_quality", "stability",
        )
    } | {
        "raw_dimensions": serializable(raw["dimensions"]),
        "raw_function_details": serializable(raw["function_details"]),
        "raw_topology_details": serializable(raw["topology_details"]),
        "raw_area_details": serializable(raw["area_details"]),
        "raw_global_details": serializable(raw["global_details"]),
        "node_mapping_records": serializable(raw["node_mapping_records"]),
        "unmatched_test_nodes": serializable(raw["unmatched_test_nodes"]),
        "candidate_extra_nodes": serializable(raw["candidate_extra_nodes"]),
    }


def result_row(result: dict[str, Any]) -> dict[str, Any]:
    raw = result["raw"]
    row = {
        "排名": result["rank"],
        "候选案例编号": result["candidate_id"],
        "候选案例路径": result["candidate_directory"],
        "origin.png路径": result["origin"],
        "任务书驱动综合匹配度": result["overall"],
        "任务书综合符合度": result["taskbook_score"],
        "强匹配分类": result["strong_class"],
        "建筑原型可用性": result["feasibility"],
        "任务书功能满足度": result["req_score"],
        "任务书关键关系满足度": result["relation_score"],
        "任务书流线代理满足度": result["circulation_score"],
        "运营完整度": result["operation_score"],
        "面积可行性门控系数": result["area_gate"],
        "非FOP目标相关面积": result["area"]["target_nonfop_total"],
        "非FOP候选相关面积": result["area"]["candidate_related_total"],
        "非FOP相关面积倍率": result["area"]["ratio"],
        "FOP面积是否剔除": "是" if result["area"]["fop_area_excluded"] else "否",
        "原CSV功能分": safe_float(raw["dimensions"].get("function")),
        "原CSV拓扑分": safe_float(raw["dimensions"].get("topology")),
        "原CSV层级分": safe_float(raw["dimensions"].get("depth")),
        "原CSV全局分": safe_float(raw["dimensions"].get("global")),
        "未匹配目标节点数": len(raw["unmatched_test_nodes"]),
        "候选额外节点数": len(raw["candidate_extra_nodes"]),
        "中位扰动排名": result["stability"]["median"],
        "90%排名下界": result["stability"]["p05"],
        "90%排名上界": result["stability"]["p95"],
        "保持Top15概率": result["stability"]["top15_probability"],
        "进入Top3概率": result["stability"]["top3_probability"],
    }
    for key in DIMS:
        row[f"{LABELS[key]}_增强分"] = result["enhanced"][key]
        row[f"{LABELS[key]}_加权贡献"] = result["contributions"][key]
    return row


def write_outputs(layout, target: dict[str, Any], profile: dict[str, Any], weights: dict[str, float], results: list[dict[str, Any]], scenarios: dict[str, Any], skipped: list[dict[str, str]], args) -> None:
    top15 = results[:15]
    write_csv(layout.match_data / "Top15_results.csv", [result_row(result) for result in top15])
    five_rows = []
    for result in top15:
        row = {
            "排名": result["rank"], "案例名称": result["candidate_id"], "任务书驱动综合匹配度": result["overall"],
            "任务书符合度": result["taskbook_score"], "强匹配分类": result["strong_class"], "建筑原型可用性": result["feasibility"],
        }
        for key in DIMS:
            row[f"{LABELS[key]}_增强分"] = result["enhanced"][key]
            row[f"{LABELS[key]}_有效权重"] = weights[key]
            row[f"{LABELS[key]}_加权贡献"] = result["contributions"][key]
        five_rows.append(row)
    write_csv(layout.match_data / "Top15_五维对比表.csv", five_rows)
    definitions = {
        "area": "剔除语义不一致根节点面积后，比较同功能总量、相关总量与功能面积配比",
        "function": "CSV功能覆盖60% + 任务书必需功能满足40%",
        "topology": "CSV拓扑55% + 任务书关键根节点关系45%",
        "depth": "CSV层级60% + 任务书流线短捷代理40%",
        "global": "CSV全局结构60% + 任务书运营完整度40%",
    }
    write_csv(layout.match_data / "五维定义与权重.csv", [{"维度": LABELS[key], "有效权重": weights[key], "任务书增强定义": definitions[key]} for key in DIMS])
    evidence = profile.get("requirements_evidence", [])
    write_csv(layout.match_data / "任务书需求抽取表.csv", evidence, fieldnames=list(evidence[0]) if evidence else ["category", "requirement", "constraint", "source", "computability", "scoring_note"])
    function_rows, relation_rows, mapping_rows, structure_rows, area_rows, topology_rows, stability_rows = [], [], [], [], [], [], []
    for result in top15:
        for function, spec in profile["required_functions"].items():
            function_rows.append({
                "排名": result["rank"], "案例名称": result["candidate_id"], "功能类型": function,
                "任务书需求数量": spec["min_nodes"], "任务书重要度": spec["weight"],
                "候选节点数": result["candidate_counts"].get(function, 0), "数量满足率": result["req_details"].get(function, 0.0),
                "候选FOP直接邻接数": direct_function_counts_from_result(result).get(function, 0),
                "最短FOP层级": minimum_depths_from_result(result).get(function, ""),
            })
        for function, spec in profile["critical_root_relations"].items():
            relation_rows.append({
                "排名": result["rank"], "案例名称": result["candidate_id"], "关键功能": function,
                "要求FOP/缓冲直接联系": spec["min_direct"], "关系重要度": spec["weight"],
                "候选直接联系数": direct_function_counts_from_result(result).get(function, 0),
                "关系满足度": result["relation_details"].get(function, 0.0),
            })
        for mapping in result["raw"]["node_mapping_records"]:
            mapping_rows.append({"排名": result["rank"], "案例名称": result["candidate_id"], **mapping})
        metrics = result["candidate_metrics"]
        structure_rows.append({
            "排名": result["rank"], "案例名称": result["candidate_id"],
            "目标节点数": target["structural_metrics"]["node_count"], "候选节点数": metrics["node_count"],
            "目标边数": target["structural_metrics"]["edge_count"], "候选边数": metrics["edge_count"],
            "目标FOP度": target["structural_metrics"]["fop_degree"], "候选FOP度": metrics["fop_degree"],
            "候选局部边数": metrics["local_edge_count"], "候选功能熵": metrics["function_entropy"],
            "任务书运营完整度": result["operation_score"],
        })
        area_rows.append({
            "排名": result["rank"], "案例名称": result["candidate_id"],
            "目标非FOP面积": result["area"]["target_nonfop_total"], "候选相关功能面积": result["area"]["candidate_related_total"],
            "面积倍率": result["area"]["ratio"], "同功能绝对面积分": result["area"]["function_abs"],
            "相关总面积分": result["area"]["related_total"], "功能配比分": result["area"]["share"],
            "任务书增强面积分": result["enhanced"]["area"], "原gm面积分_仅审计": result["area"]["raw_gm_area"],
            "FOP面积处理": "剔除" if result["area"]["fop_area_excluded"] else "同语义比较",
        })
        topology_rows.append({
            "排名": result["rank"], "案例名称": result["candidate_id"],
            "CSV拓扑分": safe_float(result["raw"]["dimensions"].get("topology")),
            "任务书关键关系分": result["relation_score"], "任务书增强拓扑分": result["enhanced"]["topology"],
            **result["raw"]["topology_details"],
        })
        stability_rows.append({
            "排名": result["rank"], "案例名称": result["candidate_id"], "综合匹配度": result["overall"],
            "中位排名": result["stability"]["median"], "90%排名下界": result["stability"]["p05"],
            "90%排名上界": result["stability"]["p95"], "保持Top15概率": result["stability"]["top15_probability"],
            "进入Top3概率": result["stability"]["top3_probability"],
        })
    write_csv(layout.match_data / "功能区覆盖对比表.csv", function_rows)
    write_csv(layout.match_data / "关键功能关系合规表.csv", relation_rows)
    write_csv(layout.match_data / "节点映射明细.csv", mapping_rows)
    write_csv(layout.match_data / "场馆结构对比表.csv", structure_rows)
    write_csv(layout.match_data / "面积规模对比明细.csv", area_rows)
    write_csv(layout.match_data / "拓扑结构对比明细.csv", topology_rows)
    write_csv(layout.match_data / "权重敏感性明细.csv", stability_rows)
    target_payload = {
        "target_directory": str(args.target_dir.resolve()), "candidate_root": str(args.candidate_root.resolve()),
        "taskbook_profile": profile, "semantics": profile["semantics"], "weights": weights,
        "target_quality": target["quality"], "target_structural_metrics": target["structural_metrics"],
        "target_nonfop_function_areas": function_areas(target),
        "input_hashes": {
            "target_nodes": sha256(args.target_dir / "nodes_good.csv"),
            "target_edges": sha256(args.target_dir / "edges_good.csv"),
            "profile": sha256(args.profile),
        },
    }
    (layout.match_data / "目标案例基准特征.json").write_text(json.dumps(serializable(target_payload), ensure_ascii=False, indent=2), encoding="utf-8")
    evidence_payload = {
        "method": "taskbook-led-five-dimensional-v2", "profile": profile, "weights": weights,
        "area_gate_formula": "0.82 + 0.18*sqrt(related_total)", "sensitivity": {"seed": args.seed, "samples": args.samples, "sigma": 0.18},
        "scenarios": scenarios, "top15": [compact_result(result) for result in top15], "skipped_candidates": skipped,
        "limitations": profile.get("noncomputable_constraints", []),
    }
    (layout.match_data / "匹配结果与任务书证据.json").write_text(json.dumps(serializable(evidence_payload), ensure_ascii=False, indent=2), encoding="utf-8")


def direct_function_counts_from_result(result: dict[str, Any]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for function, value in result["candidate_metrics"].get("fop_function_counts", {}).items():
        counts[function] = int(value)
    return counts


def minimum_depths_from_result(result: dict[str, Any]) -> dict[str, int]:
    values: dict[str, int] = {}
    for signature, count in result["candidate_metrics"].get("depth_function_counts", {}).items():
        if not count or "@" not in str(signature):
            continue
        function, depth_text = str(signature).rsplit("@", 1)
        if depth_text == "unreachable":
            continue
        try:
            depth = int(depth_text)
        except ValueError:
            continue
        values[function] = min(values.get(function, depth), depth)
    for record in result["raw"]["node_mapping_records"]:
        if record.get("candidate_node_id") is None:
            continue
        function = record.get("function") or record.get("test_function")
        depth = record.get("candidate_depth")
        if function and depth is not None:
            values[str(function)] = min(values.get(str(function), int(depth)), int(depth))
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description="任务书驱动的场馆Top15五维图匹配")
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True, help="按taskbook-profile-schema.md建立的JSON")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="允许写入已存在案例目录；只覆盖同名生成文件")
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    args.target_dir = args.target_dir.resolve()
    args.candidate_root = args.candidate_root.resolve()
    args.profile = args.profile.resolve()
    args.output_root = args.output_root.resolve()
    profile = json.loads(args.profile.read_text(encoding="utf-8-sig"))
    validate_profile(profile)
    weights = {key: safe_float(profile.get("weights", DEFAULT_WEIGHTS)[key]) for key in DIMS}
    layout = new_layout(args.output_root, args.target_dir, allow_existing=args.resume)
    target = gm.graph_from_directory(args.target_dir)
    results: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    candidate_dirs = sorted(
        [directory for directory in args.candidate_root.iterdir() if directory.is_dir()],
        key=lambda directory: gm.natural_key(directory.name),
    )
    for directory in candidate_dirs:
        if not (directory / "nodes_good.csv").is_file() or not (directory / "edges_good.csv").is_file():
            skipped.append({"candidate": directory.name, "reason": "缺少nodes_good.csv或edges_good.csv"})
            continue
        if not (directory / "origin.png").is_file():
            skipped.append({"candidate": directory.name, "reason": "缺少origin.png，无法完成正式案例索引"})
            continue
        try:
            candidate = gm.graph_from_directory(directory)
            results.append(score_candidate(target, candidate, profile, weights))
        except Exception as exc:
            skipped.append({"candidate": directory.name, "reason": f"{type(exc).__name__}: {exc}"})
    if not results:
        raise RuntimeError("没有可评分候选")
    rank_results(results)
    perturbation_stability(results, weights, args.seed, args.samples)
    scenarios = scenario_rankings(results[:15], weights)
    write_outputs(layout, target, profile, weights, results, scenarios, skipped, args)
    summary = {
        "output": str(layout.case_dir), "candidate_count": len(results), "skipped_count": len(skipped),
        "top1": results[0]["candidate_id"], "score": results[0]["overall"],
        "taskbook_score": results[0]["taskbook_score"], "feasibility": results[0]["feasibility"],
        "warning": "候选不足15个" if len(results) < 15 else "",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
