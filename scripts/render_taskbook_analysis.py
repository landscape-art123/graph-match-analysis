from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from datetime import date
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import networkx as nx
import numpy as np
from PIL import Image, ImageChops, ImageOps


SKILL_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SKILL_SCRIPTS))
import run_topology_match as gm
import render_topology_paper_analysis as render_skill


OUTPUT_ROOT = Path(".")
TARGET_ROOT = Path(".")
CANDIDATE_PARENT = Path(".")

NAVY = "#17324D"
TEAL = "#167D78"
CORAL = "#C65D4A"
GOLD = "#C99A35"
BLUE = "#4A7FA7"
PLUM = "#8064A2"
INK = "#26333B"
MUTED = "#66757F"
GRID = "#D8E0E4"
PALE = "#F4F7F8"
LIGHT_TEAL = "#DCEFEA"
LIGHT_CORAL = "#F4E4E0"
WHITE = "#FFFFFF"

DIMS = ["area", "function", "topology", "depth", "global"]
DIM_LABELS = {"area": "面积规模", "function": "功能构成", "topology": "拓扑关系", "depth": "FOP层级", "global": "全局结构"}
DIM_COLORS = {"area": BLUE, "function": TEAL, "topology": GOLD, "depth": PLUM, "global": CORAL}
BASE_WEIGHTS = {"area": 0.35, "function": 0.28, "topology": 0.23, "depth": 0.09, "global": 0.05}
LETTERS = {"A": "面积主导", "B": "功能主导", "C": "拓扑主导", "D": "FOP层级主导", "E": "全局结构主导"}
FUNCTION_COLORS = {
    "FOP": NAVY, "Training": TEAL, "Athlete": CORAL, "Competition Management": GOLD,
    "Press and Broadcast": PLUM, "Venue Operations": BLUE, "VIP": "#698D65",
    "Commercial": "#B36C8F", "Spectator": "#577C9B", "Ancillary": "#7A8D9B",
    "Security": "#8B6F47", "Horizontal Circulation": "#5C8794", "Vertical Circulation": "#927A65",
}


def configure_style() -> None:
    render_skill.configure_style()
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
    })


def natural_key(value: str) -> tuple[Any, ...]:
    return gm.natural_key(value)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except Exception:
        return default


def serializable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [serializable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def setup_case(case_name: str) -> dict[str, Path]:
    base = OUTPUT_ROOT / case_name
    # The builder is intentionally idempotent inside the user-designated new
    # output root so an interrupted render can resume and overwrite only files
    # produced by this same task.
    paths = {
        "base": base,
        "data": base / "01_Top15强匹配数据",
        "top3": base / "02_Top3重点详细分析图",
        "top15": base / "03_Top15综合分析图",
        "ae": base / "04_A-E单项权值放大分类汇总",
        "strong": base / "05_Top15带权值强分类汇总",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def function_counts(graph: dict[str, Any]) -> Counter[str]:
    return Counter(graph["nodes"][nid]["function"] for nid in graph["non_fop"])



def function_areas(graph: dict[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {}
    for nid in graph["non_fop"]:
        node = graph["nodes"][nid]
        values[node["function"]] = values.get(node["function"], 0.0) + safe_float(node.get("area"))
    return values


def weighted_requirement_score(counts: Counter[str], requirements: dict[str, tuple[int, float]]) -> tuple[float, dict[str, float]]:
    details: dict[str, float] = {}
    total = 0.0
    weight_total = 0.0
    for function, (needed, weight) in requirements.items():
        value = min(counts.get(function, 0) / max(needed, 1), 1.0)
        details[function] = value
        total += value * weight
        weight_total += weight
    return (total / weight_total if weight_total else 0.0), details


def direct_function_counts(graph: dict[str, Any]) -> Counter[str]:
    return Counter(graph["nodes"][nid]["function"] for nid in graph["fop_adjacent"] if nid in graph["nodes"])


def min_depths(graph: dict[str, Any]) -> dict[str, int]:
    result: dict[str, int] = {}
    for nid in graph["non_fop"]:
        depth = graph["depth"].get(nid)
        if depth is None:
            continue
        function = graph["nodes"][nid]["function"]
        result[function] = min(result.get(function, int(depth)), int(depth))
    return result


def critical_relation_score(graph: dict[str, Any], critical: dict[str, tuple[int, float]]) -> tuple[float, dict[str, float]]:
    direct = direct_function_counts(graph)
    score, details = weighted_requirement_score(direct, critical)
    return score, details


def flow_score(graph: dict[str, Any], requirements: dict[str, tuple[int, float]]) -> tuple[float, dict[str, float]]:
    depths = min_depths(graph)
    details: dict[str, float] = {}
    total = 0.0
    weight_total = 0.0
    for function, (desired, weight) in requirements.items():
        actual = depths.get(function)
        if actual is None:
            value = 0.0
        elif actual <= desired:
            value = 1.0
        else:
            value = math.exp(-0.75 * (actual - desired))
        details[function] = value
        total += value * weight
        weight_total += weight
    return (total / weight_total if weight_total else 0.0), details


def share_similarity(target_areas: dict[str, float], candidate_areas: dict[str, float]) -> float:
    functions = [f for f, area in target_areas.items() if area > 0]
    t_total = sum(target_areas[f] for f in functions)
    c_total = sum(candidate_areas.get(f, 0.0) for f in functions)
    if t_total <= 0 or c_total <= 0:
        return 0.0
    l1 = sum(abs(target_areas[f] / t_total - candidate_areas.get(f, 0.0) / c_total) for f in functions)
    return max(0.0, 1.0 - 0.5 * l1)


def area_evidence(target: dict[str, Any], candidate: dict[str, Any], raw: dict[str, Any]) -> dict[str, float]:
    target_areas = function_areas(target)
    candidate_areas = function_areas(candidate)
    common = [f for f, value in target_areas.items() if value > 0]
    if common:
        weights = np.array([math.sqrt(target_areas[f]) for f in common], dtype=float)
        scores = np.array([gm.ratio_similarity(target_areas[f], candidate_areas.get(f, 0.0), 1.5) for f in common], dtype=float)
        function_abs = float(np.average(scores, weights=weights))
    else:
        function_abs = 0.0
    target_total = sum(target_areas.values())
    candidate_total = sum(candidate_areas.get(f, 0.0) for f in common)
    related_total = gm.ratio_similarity(target_total, candidate_total, 1.5)
    share = share_similarity(target_areas, candidate_areas)
    # Absolute scale dominates architectural feasibility; composition remains
    # supporting evidence so a percentage pattern cannot rescue a 20x mismatch.
    score = 0.60 * function_abs + 0.30 * related_total + 0.10 * share
    return {
        "score": score,
        "function_abs": function_abs,
        "related_total": related_total,
        "share": share,
        "target_nonfop_total": target_total,
        "candidate_related_total": candidate_total,
        "ratio": (candidate_total / target_total) if target_total > 0 else math.nan,
        "raw_gm_area": safe_float(raw["dimensions"].get("area")),
        "fop_area_excluded": 1.0,
    }


def operation_completeness(counts: Counter[str], profile: dict[str, Any]) -> float:
    supplemental = ["Spectator", "VIP", "Security", "Horizontal Circulation", "Ancillary", "Commercial", "Venue Operations"]
    available = [f for f in supplemental if f in profile["required"]]
    if not available:
        return 0.0
    presence = sum(1.0 for f in available if counts.get(f, 0) > 0) / len(available)
    diversity = min(len([f for f, c in counts.items() if c > 0]) / 10.0, 1.0)
    return 0.75 * presence + 0.25 * diversity


def score_candidate(target: dict[str, Any], candidate: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    raw = gm.score_candidate(target, candidate, {"boundary_score": 0.0}, 1.5, 1.0)
    raw["dimensions"]["boundary"] = None
    counts = function_counts(candidate)
    req_score, req_details = weighted_requirement_score(counts, profile["required"])
    relation_score, relation_details = critical_relation_score(candidate, profile["critical"])
    circulation_score, circulation_details = flow_score(candidate, profile["flow_depth"])
    area = area_evidence(target, candidate, raw)
    operation = operation_completeness(counts, profile)
    csv_depth = safe_float(raw["dimensions"].get("depth"))
    enhanced = {
        "area": area["score"],
        "function": 0.60 * safe_float(raw["dimensions"].get("function")) + 0.40 * req_score,
        "topology": 0.55 * safe_float(raw["dimensions"].get("topology")) + 0.45 * relation_score,
        "depth": 0.60 * csv_depth + 0.40 * circulation_score,
        "global": 0.60 * safe_float(raw["dimensions"].get("global")) + 0.40 * operation,
    }
    # Continuous area viability gate demotes function-rich but physically
    # implausible precedents without suppressing the required Top15 output.
    area_gate = 0.82 + 0.18 * math.sqrt(max(0.0, min(1.0, area["related_total"])))
    contributions = {k: enhanced[k] * BASE_WEIGHTS[k] * area_gate for k in DIMS}
    overall = sum(contributions.values())
    taskbook_score = 0.23 * req_score + 0.25 * relation_score + 0.15 * circulation_score + 0.12 * operation + 0.25 * area["score"]
    sorted_dims = sorted(DIMS, key=lambda k: contributions[k], reverse=True)
    if contributions[sorted_dims[0]] - contributions[sorted_dims[1]] < 0.025:
        strong_class = f"{DIM_LABELS[sorted_dims[0]]}-{DIM_LABELS[sorted_dims[1]]}协同型"
    else:
        strong_class = f"{DIM_LABELS[sorted_dims[0]]}主导型"
    if req_score >= 0.86 and relation_score >= 0.80 and area["score"] >= 0.58 and overall >= 0.68:
        feasibility = "可作为重点原型"
    elif req_score >= 0.72 and relation_score >= 0.62 and overall >= 0.56:
        feasibility = "条件式原型"
    elif req_score >= 0.55 and overall >= 0.44:
        feasibility = "局部组织参考"
    else:
        feasibility = "不建议直接原型化"
    return {
        "candidate_id": candidate["directory"].name,
        "candidate_directory": str(candidate["directory"]),
        "origin": str(candidate["directory"] / "origin.png"),
        "overall": overall,
        "taskbook_score": taskbook_score,
        "enhanced": enhanced,
        "contributions": contributions,
        "strong_class": strong_class,
        "feasibility": feasibility,
        "req_score": req_score,
        "req_details": req_details,
        "relation_score": relation_score,
        "relation_details": relation_details,
        "circulation_score": circulation_score,
        "circulation_details": circulation_details,
        "operation_score": operation,
        "area_gate": area_gate,
        "area": area,
        "raw": raw,
        "candidate_counts": dict(counts),
        "candidate_metrics": candidate["structural_metrics"],
        "candidate_quality": candidate["quality"],
    }


def rank_results(results: list[dict[str, Any]]) -> None:
    results.sort(key=lambda r: (-r["overall"], -r["taskbook_score"], natural_key(r["candidate_id"])))
    for i, result in enumerate(results, 1):
        result["rank"] = i


def perturbation_stability(results: list[dict[str, Any]], seed: int = 20260813, samples: int = 1000) -> None:
    rng = np.random.default_rng(seed)
    base = np.array([BASE_WEIGHTS[k] for k in DIMS], dtype=float)
    score_matrix = np.array([[r["enhanced"][k] * r["area_gate"] for k in DIMS] for r in results], dtype=float)
    ranks = np.empty((samples, len(results)), dtype=np.int16)
    for i in range(samples):
        weights = base * np.exp(rng.normal(0.0, 0.18, size=len(DIMS)))
        weights /= weights.sum()
        scores = score_matrix @ weights
        order = np.argsort(-scores, kind="stable")
        rank = np.empty(len(results), dtype=np.int16)
        rank[order] = np.arange(1, len(results) + 1)
        ranks[i] = rank
    for idx, result in enumerate(results):
        values = ranks[:, idx]
        result["stability"] = {
            "median": float(np.median(values)),
            "p05": int(np.quantile(values, 0.05, method="nearest")),
            "p95": int(np.quantile(values, 0.95, method="nearest")),
            "top15_probability": float(np.mean(values <= 15)),
            "top3_probability": float(np.mean(values <= 3)),
        }


def scenario_rankings(top15: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    scenarios: dict[str, dict[str, Any]] = {}
    letters = ["A", "B", "C", "D", "E"]
    for letter, focus in zip(letters, DIMS):
        remainder = 1.0 - BASE_WEIGHTS[focus]
        weights = {k: (0.55 if k == focus else 0.45 * BASE_WEIGHTS[k] / remainder) for k in DIMS}
        ranked = sorted(top15, key=lambda r: (-sum(r["enhanced"][k] * weights[k] * r["area_gate"] for k in DIMS), natural_key(r["candidate_id"])))
        items = []
        for i, result in enumerate(ranked, 1):
            items.append({"rank": i, "candidate_id": result["candidate_id"], "score": sum(result["enhanced"][k] * weights[k] * result["area_gate"] for k in DIMS)})
        scenarios[letter] = {"focus": focus, "weights": weights, "items": items}
    return scenarios


def result_row(result: dict[str, Any]) -> dict[str, Any]:
    raw = result["raw"]
    row: dict[str, Any] = {
        "排名": result["rank"], "候选案例编号": result["candidate_id"], "候选案例路径": result["candidate_directory"],

        "origin.png路径": result["origin"], "任务书驱动综合匹配度": result["overall"], "任务书综合符合度": result["taskbook_score"],
        "强匹配分类": result["strong_class"], "建筑原型可用性": result["feasibility"],
        "任务书功能满足度": result["req_score"], "任务书关键关系满足度": result["relation_score"],
        "任务书流线代理满足度": result["circulation_score"], "运营完整度": result["operation_score"],
        "面积可行性门控系数": result["area_gate"],
        "非FOP目标相关面积": result["area"]["target_nonfop_total"], "非FOP候选相关面积": result["area"]["candidate_related_total"],
        "非FOP相关面积倍率": result["area"]["ratio"], "FOP面积是否剔除": "是（目标FOP与候选缓冲根节点语义不同）",
        "原CSV功能分": safe_float(raw["dimensions"].get("function")), "原CSV拓扑分": safe_float(raw["dimensions"].get("topology")),
        "原CSV层级分": safe_float(raw["dimensions"].get("depth")), "原CSV全局分": safe_float(raw["dimensions"].get("global")),
        "未匹配目标节点数": len(raw["unmatched_test_nodes"]), "候选额外节点数": len(raw["candidate_extra_nodes"]),
        "中位扰动排名": result["stability"]["median"], "90%排名下界": result["stability"]["p05"],
        "90%排名上界": result["stability"]["p95"], "保持Top15概率": result["stability"]["top15_probability"],
    }
    for key in DIMS:
        row[f"{DIM_LABELS[key]}_任务书增强分"] = result["enhanced"][key]
        row[f"{DIM_LABELS[key]}_有效权重"] = BASE_WEIGHTS[key]
        row[f"{DIM_LABELS[key]}_加权贡献"] = result["contributions"][key]
    return row


def write_case_data(paths: dict[str, Path], case_name: str, profile: dict[str, Any], target: dict[str, Any], results: list[dict[str, Any]], scenarios: dict[str, Any], skipped: list[dict[str, str]]) -> None:
    top15 = results[:15]
    rows = [result_row(r) for r in top15]
    write_csv(paths["data"] / "Top15_results.csv", rows)
    five_rows = []
    for r in top15:
        row = {"排名": r["rank"], "案例名称": r["candidate_id"], "任务书驱动综合匹配度": r["overall"], "任务书符合度": r["taskbook_score"], "强匹配分类": r["strong_class"], "建筑原型可用性": r["feasibility"]}
        for key in DIMS:
            row[f"{DIM_LABELS[key]}_增强分"] = r["enhanced"][key]
            row[f"{DIM_LABELS[key]}_有效权重"] = BASE_WEIGHTS[key]
            row[f"{DIM_LABELS[key]}_加权贡献"] = r["contributions"][key]
        five_rows.append(row)
    write_csv(paths["data"] / "Top15_五维对比表.csv", five_rows)
    weight_rows = []
    for key in DIMS:
        definitions = {
            "area": "剔除FOP/缓冲根节点面积后，比较同功能总量、相关总量与功能面积配比",
            "function": "CSV功能覆盖60% + 任务书必需功能/数量满足40%",
            "topology": "CSV拓扑证据55% + 任务书关键功能与缓冲根节点关系45%",
            "depth": "CSV层级60% + 任务书分流/到场短捷性代理40%",
            "global": "CSV全局结构60% + 观众/VIP/安保/交通/辅助等运营完整度40%",
        }
        weight_rows.append({"维度": DIM_LABELS[key], "有效权重": BASE_WEIGHTS[key], "任务书增强定义": definitions[key], "设计含义": f"用于判断{DIM_LABELS[key]}能否迁移到方案设计"})
    write_csv(paths["data"] / "五维定义与权重.csv", weight_rows)
    req_rows = []
    for category, requirement, constraint, source, computability in profile["requirements"]:
        req_rows.append({"类别": category, "任务书要求": requirement, "约束级别": constraint, "来源位置": source, "本轮计算方式/限制": computability})
    write_csv(paths["data"] / "任务书需求抽取表.csv", req_rows)
    function_rows = []
    relation_rows = []
    mapping_rows = []
    structure_rows = []
    area_rows = []
    stability_rows = []
    for r in top15:
        raw = r["raw"]
        functions = sorted(profile["required"], key=lambda f: (-profile["required"][f][1], f))
        for function in functions:
            needed, weight = profile["required"][function]
            function_rows.append({"排名": r["rank"], "案例名称": r["candidate_id"], "功能类型": function, "任务书需求数量": needed, "任务书重要度": weight, "候选节点数": r["candidate_counts"].get(function, 0), "数量满足率": r["req_details"].get(function, 0.0), "候选FOP直接邻接数": r["candidate_metrics"]["fop_function_counts"].get(function, 0), "最短FOP层级": min_depths_from_result(r).get(function, "")})
        for function, (needed, weight) in profile["critical"].items():
            relation_rows.append({"排名": r["rank"], "案例名称": r["candidate_id"], "关键功能": function, "要求FOP/缓冲直接联系": needed, "关系重要度": weight, "候选直接联系数": r["candidate_metrics"]["fop_function_counts"].get(function, 0), "关系满足度": r["relation_details"].get(function, 0.0)})
        for item in raw["node_mapping_records"]:
            mapping_rows.append({"排名": r["rank"], "案例名称": r["candidate_id"], **item})
        m = r["candidate_metrics"]
        structure_rows.append({"排名": r["rank"], "案例名称": r["candidate_id"], "目标节点数": target["structural_metrics"]["node_count"], "候选节点数": m["node_count"], "目标边数": target["structural_metrics"]["edge_count"], "候选边数": m["edge_count"], "目标FOP度": target["structural_metrics"]["fop_degree"], "候选FOP度": m["fop_degree"], "候选局部边数": m["local_edge_count"], "候选功能熵": m["function_entropy"], "任务书运营完整度": r["operation_score"]})
        topo = raw["topology_details"]
        area_rows.append({"排名": r["rank"], "案例名称": r["candidate_id"], "目标非FOP面积": r["area"]["target_nonfop_total"], "候选相关功能面积": r["area"]["candidate_related_total"], "面积倍率": r["area"]["ratio"], "同功能绝对面积分": r["area"]["function_abs"], "相关总面积分": r["area"]["related_total"], "功能配比分": r["area"]["share"], "任务书增强面积分": r["enhanced"]["area"], "原gm面积分_仅审计": r["area"]["raw_gm_area"], "FOP面积处理": "剔除：目标为竞赛场地，候选根为缓冲区代理"})
        stability_rows.append({"排名": r["rank"], "案例名称": r["candidate_id"], "综合匹配度": r["overall"], "中位排名": r["stability"]["median"], "90%排名下界": r["stability"]["p05"], "90%排名上界": r["stability"]["p95"], "保持Top15概率": r["stability"]["top15_probability"], "进入Top3概率": r["stability"]["top3_probability"]})
        r["topology_audit_row"] = {"排名": r["rank"], "案例名称": r["candidate_id"], "CSV拓扑分": safe_float(raw["dimensions"].get("topology")), "任务书关键关系分": r["relation_score"], "任务书增强拓扑分": r["enhanced"]["topology"], **topo}
    write_csv(paths["data"] / "功能区覆盖对比表.csv", function_rows)
    write_csv(paths["data"] / "关键功能关系合规表.csv", relation_rows)
    write_csv(paths["data"] / "节点映射明细.csv", mapping_rows)
    write_csv(paths["data"] / "场馆结构对比表.csv", structure_rows)
    write_csv(paths["data"] / "面积规模对比明细.csv", area_rows)
    write_csv(paths["data"] / "拓扑结构对比明细.csv", [r["topology_audit_row"] for r in top15])
    write_csv(paths["data"] / "权重敏感性明细.csv", stability_rows)
    target_area = sum(safe_float(target["nodes"][nid].get("area")) for nid in target["non_fop"])
    payload = {
        "case": case_name,
        "target_directory": str(TARGET_ROOT / case_name),
        "taskbook": str(TARGET_ROOT / case_name / profile["taskbook"]),
        "taskbook_profile": profile,
        "target_csv_quality": target["quality"],
        "target_structural_metrics": target["structural_metrics"],
        "target_nonfop_area": target_area,
        "target_csv_vs_taskbook_scope_warning": f"CSV非FOP功能面积合计 {target_area:.1f}，任务书全项目/单体总建面 {profile['gross_area']}㎡；二者范围与口径不一致，禁止用总建面自动缩放CSV。",
        "root_semantic_warning": "目标FOP为竞赛场地；候选库L1_TF根节点为缓存区替换FOP。FOP面积不进入增强面积分，根节点用于关系拓扑。",
        "site_outline_status": profile["site_outline"],
        "effective_weights": BASE_WEIGHTS,
        "area_half_ratio": 1.5,
        "sensitivity": {"samples": 1000, "seed": 20260813, "weight_lognormal_sigma": 0.18},
        "skipped_candidates": skipped,
        "A-E_scenarios": scenarios,
        "top15": [compact_result(r) for r in top15],
    }
    (paths["data"] / "目标案例基准特征.json").write_text(json.dumps(serializable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    (paths["data"] / "匹配结果与任务书证据.json").write_text(json.dumps(serializable({"profile": profile, "weights": BASE_WEIGHTS, "scenarios": scenarios, "results": [compact_result(r) for r in top15]}), ensure_ascii=False, indent=2), encoding="utf-8")


def min_depths_from_result(result: dict[str, Any]) -> dict[str, int]:
    values: dict[str, int] = {}
    for record in result["raw"]["node_mapping_records"]:
        cid = record.get("candidate_node_id")
        function = record.get("function")
        depth = record.get("candidate_depth")
        if cid is None or depth is None or function == "FOP":
            continue
        values[function] = min(values.get(function, int(depth)), int(depth))
    return values


def compact_result(r: dict[str, Any]) -> dict[str, Any]:
    raw = r["raw"]
    return {
        "rank": r["rank"], "candidate_id": r["candidate_id"], "candidate_directory": r["candidate_directory"], "origin": r["origin"],
        "overall": r["overall"], "taskbook_score": r["taskbook_score"], "enhanced": r["enhanced"], "contributions": r["contributions"],
        "strong_class": r["strong_class"], "feasibility": r["feasibility"], "req_score": r["req_score"], "req_details": r["req_details"],
        "relation_score": r["relation_score"], "relation_details": r["relation_details"], "circulation_score": r["circulation_score"],
        "circulation_details": r["circulation_details"], "operation_score": r["operation_score"], "area_gate": r["area_gate"], "area": r["area"],
        "candidate_counts": r["candidate_counts"], "candidate_metrics": r["candidate_metrics"], "candidate_quality": r["candidate_quality"],
        "stability": r["stability"], "raw_dimensions": raw["dimensions"], "raw_function_details": raw["function_details"],
        "raw_topology_details": raw["topology_details"], "raw_area_details": raw["area_details"], "raw_global_details": raw["global_details"],
        "node_mapping_records": raw["node_mapping_records"], "unmatched_test_nodes": raw["unmatched_test_nodes"], "candidate_extra_nodes": raw["candidate_extra_nodes"],
    }


def paper_figure(title: str, subtitle: str = "") -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(16, 9), dpi=240)
    fig.patch.set_facecolor(WHITE)
    ax = fig.add_axes([0.09, 0.14, 0.84, 0.70])
    fig.text(0.055, 0.925, title, fontsize=22, fontweight="bold", color=NAVY, ha="left", va="top")
    if subtitle:
        fig.text(0.055, 0.875, subtitle, fontsize=10.5, color=MUTED, ha="left", va="top")
    fig.add_artist(plt.Line2D([0.055, 0.945], [0.848, 0.848], transform=fig.transFigure, color=TEAL, linewidth=1.6))
    return fig, ax


def footer(fig: plt.Figure, text: str) -> None:
    fig.text(0.055, 0.035, text, fontsize=8.5, color=MUTED, ha="left")
    fig.text(0.945, 0.035, f"TASKBOOK-LED VENUE MATCHING | {date.today().isoformat()}", fontsize=8, color="#93A0A8", ha="right")


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240, facecolor=WHITE, bbox_inches=None)
    plt.close(fig)


def clean_axis(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)


def plot_taskbook_profile(path: Path, profile: dict[str, Any], target: dict[str, Any]) -> None:
    fig, ax = paper_figure("任务书约束画像", f"{profile['project_type']} | {profile['scope']}")
    categories = ["规模", "功能", "关键关系", "流线分离", "场地轮廓", "专项系统"]
    computable = [0.35, 0.95, 0.90, 0.65, 0.0, 0.15]
    colors = [GOLD, TEAL, TEAL, BLUE, CORAL, PLUM]
    y = np.arange(len(categories))
    ax.barh(y, computable, color=colors, height=0.58)
    ax.set_yticks(y, categories, fontsize=12)
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()
    ax.set_xlabel("本轮可计算程度（1=可由任务书+CSV直接核验）")
    for yi, value in zip(y, computable):
        ax.text(value + 0.02, yi, f"{value:.0%}", va="center", fontsize=11, color=INK, fontweight="bold")
    clean_axis(ax)
    footer(fig, f"总建面 {profile['gross_area']:,}㎡ | 座席 {profile['seats']:,} | {profile['storeys']}；场地轮廓状态：{profile['site_outline']}")
    save(fig, path)


def plot_top15_ranking(path: Path, results: list[dict[str, Any]], profile: dict[str, Any]) -> None:
    top15 = results[:15]
    labels = [f"#{r['rank']:02d}  案例 {r['candidate_id']}" for r in top15][::-1]
    values = [r["overall"] for r in top15][::-1]
    colors = [TEAL if r["rank"] <= 3 else BLUE if r["rank"] <= 8 else "#8EA7B5" for r in top15][::-1]
    fig, ax = paper_figure("Top15 任务书驱动强匹配排序", "五维增强综合分：CSV为基础，任务书功能/关系/流线要求嵌入各维度")
    y = np.arange(len(labels))
    ax.barh(y, values, color=colors, height=0.62)
    ax.set_yticks(y, labels, fontsize=10)
    ax.set_xlim(0, min(1.0, max(values) * 1.22))
    ax.set_xlabel("任务书驱动综合匹配度")
    for yi, value in zip(y, values):
        ax.text(value + 0.006, yi, f"{value:.3f}", va="center", fontsize=9.5, fontweight="bold", color=NAVY)
    clean_axis(ax)
    root_note = "根节点面积已剔除" if not profile.get("semantics", {}).get("compare_root_area") else "根节点同语义面积已参与比较"
    footer(fig, f"排名不使用图像颜色/文字；candidate origin.png仅用于人工复核；{root_note}。")
    save(fig, path)


def heatmap(path: Path, title: str, subtitle: str, rows: list[str], cols: list[str], matrix: np.ndarray, foot: str, cmap: str | LinearSegmentedColormap = "YlGnBu") -> None:
    fig, ax = paper_figure(title, subtitle)
    image = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(cols)), cols, fontsize=10)
    ax.set_yticks(np.arange(len(rows)), rows, fontsize=9)
    ax.tick_params(length=0)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color=WHITE if v > 0.62 else INK)
    cb = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("匹配/满足度")
    footer(fig, foot)
    save(fig, path)


def plot_prototype_diagnostic(path: Path, top15: list[dict[str, Any]]) -> None:
    fig, ax = paper_figure(
        "建筑原型可用性诊断",
        "横轴任务书综合符合度，纵轴非FOP相关面积倍率（对数）；气泡大小为关键关系满足度，颜色为综合分",
    )
    xs = [r["taskbook_score"] for r in top15]
    ys = [max(r["area"]["ratio"], 0.001) for r in top15]
    sizes = [140 + 420 * r["relation_score"] for r in top15]
    scat = ax.scatter(
        xs,
        ys,
        s=sizes,

        c=[r["overall"] for r in top15],
        cmap="viridis",
        alpha=0.82,
        edgecolor=WHITE,
        linewidth=1.2,
        zorder=3,
    )
    for r, xval, yval in zip(top15, xs, ys):
        ax.annotate(
            f"{r['rank']:02d}",
            (xval, yval),
            ha="center",
            va="center",
            fontsize=7.8,
            color=WHITE,
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=1.2, foreground=NAVY)],
        )
    ax.axvspan(0.62, 1.0, color="#EAF3F0", alpha=0.62, zorder=0)
    ax.axhspan(0.67, 1.50, color="#D9EEE8", alpha=0.80, zorder=0)
    ax.axvline(0.62, color=GRID, linestyle="--", zorder=1)
    ax.axhline(0.67, color=GRID, linestyle="--", zorder=1)
    ax.axhline(1.50, color=GRID, linestyle="--", zorder=1)
    ax.set_yscale("log")
    ymin = max(0.001, min(ys) / 2.0)
    ymax = max(3.0, max(ys) * 1.8)
    ax.set_xlim(max(0.0, min(xs) - 0.08), min(1.0, max(max(xs) + 0.10, 0.72)))
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("任务书综合符合度")
    ax.set_ylabel("候选 / 目标 非FOP相关面积倍率（log）")
    clean_axis(ax, "both")
    ax.text(0.985, 0.985, "任务书≥0.62 且面积倍率0.67–1.50\n优先进入建筑原型研究", transform=ax.transAxes, ha="right", va="top", fontsize=9.5, color=TEAL, fontweight="bold")
    index_lines = []
    for start in (0, 8):
        index_lines.append("   |   ".join(f"#{r['rank']:02d}=案例{r['candidate_id']}" for r in top15[start:start + 8]))
    fig.text(0.055, 0.064, "\n".join(index_lines), fontsize=7.8, color=MUTED, va="bottom", linespacing=1.45)
    fig.colorbar(scat, ax=ax, fraction=0.025, pad=0.02).set_label("综合匹配度")
    footer(fig, "绿色交叠区是首轮原型候选区；面积采用CSV实值且剔除语义不一致的FOP/缓冲根节点面积。")
    save(fig, path)


def plot_global_figures(paths: dict[str, Path], profile: dict[str, Any], target: dict[str, Any], results: list[dict[str, Any]], scenarios: dict[str, Any]) -> None:
    top15 = results[:15]
    plot_taskbook_profile(paths["top3"] / "00_任务书约束画像.png", profile, target)
    plot_top15_ranking(paths["top15"] / "01_Top15任务书驱动强匹配排序.png", results, profile)
    rows = [f"#{r['rank']:02d} {r['candidate_id']}" for r in top15]
    task_cols = ["功能满足", "关键关系", "流线代理", "运营完整", "面积证据"]
    matrix = np.array([[r["req_score"], r["relation_score"], r["circulation_score"], r["operation_score"], r["area"]["score"]] for r in top15])
    heatmap(paths["top15"] / "02_Top15任务书合规热图.png", "Top15 任务书合规热图", "将不可直接从CSV证明的座席、总建面、场地轮廓留作人工复核，不伪造得分", rows, task_cols, matrix, "任务书要求来自项目规模、功能组织、流线和竞赛运行条款。")
    dim_matrix = np.array([[r["enhanced"][k] for k in DIMS] for r in top15])
    heatmap(paths["top15"] / "03_Top15五维增强得分热图.png", "Top15 五维增强得分", "面积/功能/拓扑/FOP层级/全局结构均已嵌入任务书证据", rows, [DIM_LABELS[k] for k in DIMS], dim_matrix, "每一格均可追溯至01文件夹中的拆分CSV。")
    fig, ax = paper_figure("CSV相似与任务书符合的交叉验证", "右上象限才具备较强建筑原型价值；高CSV低任务书仅适合局部拓扑借鉴")
    x = [np.mean([safe_float(r["raw"]["dimensions"].get(k)) for k in ["function", "topology", "depth", "global"]]) for r in results]
    y = [r["taskbook_score"] for r in results]
    c = [r["overall"] for r in results]
    ax.scatter(x, y, c=c, cmap="viridis", s=32, alpha=0.62, edgecolors="none")
    ax.axvline(float(np.median(x)), color=GRID, linestyle="--")
    ax.axhline(float(np.median(y)), color=GRID, linestyle="--")
    for r, xv, yv in zip(results[:3], x[:3], y[:3]):
        ax.annotate(f"#{r['rank']} {r['candidate_id']}", (xv, yv), xytext=(6, 7), textcoords="offset points", color=NAVY, fontsize=9, fontweight="bold")
    ax.set_xlabel("CSV功能-拓扑基础证据均值")
    ax.set_ylabel("任务书符合度")
    clean_axis(ax, "both")
    footer(fig, "颜色表示最终五维综合分；origin.png不参与散点坐标。")
    save(fig, paths["top15"] / "04_CSV与任务书交叉验证散点.png")
    fig, ax = paper_figure("非FOP功能面积适配诊断", "候选根为缓冲区代理，目标根为竞赛场地；两者面积禁止直接比较")
    ratios = [max(r["area"]["ratio"], 1e-6) for r in top15]
    area_scores = [r["area"]["score"] for r in top15]
    scatter = ax.scatter(np.log10(ratios), area_scores, c=[r["overall"] for r in top15], cmap="viridis", s=95, edgecolor=WHITE, linewidth=0.8)
    for r, xv, yv in zip(top15, np.log10(ratios), area_scores):
        ax.annotate(str(r["candidate_id"]), (xv, yv), xytext=(4, 5), textcoords="offset points", fontsize=8, color=NAVY)
    ax.axvline(0, color=CORAL, linestyle="--", linewidth=1)
    ax.set_xlabel("log10(候选相关功能面积 / 目标非FOP功能面积)")
    ax.set_ylabel("增强面积得分")
    clean_axis(ax, "both")
    fig.colorbar(scatter, ax=ax, fraction=0.025, pad=0.02).set_label("综合匹配度")
    footer(fig, "面积采用原CSV单位，不自动换算；任务书总建面与局部CSV范围不一致，仅作为范围审计。")
    save(fig, paths["top15"] / "05_非FOP功能面积适配诊断.png")
    req_functions = sorted(profile["required"], key=lambda f: (-profile["required"][f][1], f))
    req_matrix = np.array([[r["req_details"].get(f, 0.0) for f in req_functions] for r in top15])
    heatmap(paths["top15"] / "06_Top15任务书功能覆盖矩阵.png", "Top15 任务书功能覆盖矩阵", "同时检查CSV内目标功能与任务书新增的观众、VIP、安保、交通、辅助需求", rows, req_functions, req_matrix, "1.00表示达到任务书建议数量；不足按比例计分。")
    crit_functions = sorted(profile["critical"], key=lambda f: (-profile["critical"][f][1], f))
    rel_matrix = np.array([[r["relation_details"].get(f, 0.0) for f in crit_functions] for r in top15])
    heatmap(paths["top15"] / "07_Top15关键功能关系矩阵.png", "Top15 关键功能关系矩阵", "核验任务书要求的FOP外围缓冲联系；候选FOP仅作缓冲根节点代理", rows, crit_functions, rel_matrix, "关系分来自候选CSV边，不从平面图颜色或视觉距离推断。")
    fig, ax = paper_figure("Top15 权重敏感性与排名稳定性", "1000次确定性权重扰动；线段为90%排名区间，圆点为中位排名")
    y = np.arange(len(top15))
    lows = np.array([r["stability"]["p05"] for r in top15])
    highs = np.array([r["stability"]["p95"] for r in top15])
    med = np.array([r["stability"]["median"] for r in top15])
    ax.hlines(y, lows, highs, color="#8EA7B5", linewidth=3)
    ax.scatter(med, y, c=[r["stability"]["top15_probability"] for r in top15], cmap="viridis", vmin=0, vmax=1, s=90, zorder=3)
    ax.set_yticks(y, rows)
    ax.set_xlabel("扰动后排名（越靠左越稳定）")
    ax.invert_yaxis()
    ax.invert_xaxis()
    clean_axis(ax)
    footer(fig, "随机种子20260813；五维权重按lognormal σ=0.18扰动并重新归一化。")
    save(fig, paths["top15"] / "08_Top15权重敏感性.png")
    fig, ax = paper_figure("A-E 单项权值放大后的名次迁移", "A面积、B功能、C拓扑、D FOP层级、E全局结构；均只在原Top15内重排")
    letters = list(scenarios)
    candidates = [r["candidate_id"] for r in top15]
    for candidate in candidates:
        ranks = []
        for letter in letters:
            item = next(x for x in scenarios[letter]["items"] if x["candidate_id"] == candidate)
            ranks.append(item["rank"])
        base_rank = next(r["rank"] for r in top15 if r["candidate_id"] == candidate)
        color = TEAL if base_rank <= 3 else "#9AB0BC"
        ax.plot(letters, ranks, marker="o", markersize=4.5, linewidth=1.5 if base_rank <= 3 else 0.8, color=color, alpha=0.9 if base_rank <= 3 else 0.55)
        if base_rank <= 3:
            ax.text(letters[-1], ranks[-1], f"  {candidate}", va="center", fontsize=8.5, color=NAVY, fontweight="bold")
    ax.set_ylim(15.5, 0.5)
    ax.set_ylabel("场景排名")
    ax.grid(color=GRID, linewidth=0.7)
    footer(fig, "主导维度55%，其余45%按基础有效权重比例分配；A-E是设计视角，不是优劣等级。")
    save(fig, paths["top15"] / "09_A-E权值场景名次迁移.png")
    plot_prototype_diagnostic(paths["top15"] / "10_建筑原型可用性诊断.png", top15)


def crop_origin(path: Path) -> Image.Image:
    image = Image.open(path).convert("RGB")
    bg = Image.new("RGB", image.size, "white")
    diff = ImageOps.grayscale(ImageChops.difference(image, bg))
    bbox = diff.getbbox()
    if bbox:
        image = image.crop(bbox)
    return image


def candidate_title(result: dict[str, Any]) -> str:
    return f"#{result['rank']:02d}  案例 {result['candidate_id']} | {result['strong_class']} | {result['overall']:.3f}"


def plot_origin_review(path: Path, result: dict[str, Any], profile: dict[str, Any]) -> None:
    fig, ax = paper_figure(candidate_title(result), "origin.png人工复核：只检查平面组织、标注完整性与可读性；不参与正式得分")
    image = crop_origin(Path(result["origin"]))
    ax.imshow(image)
    ax.axis("off")
    footer(fig, f"任务书范围：{profile['scope']}；颜色、文字、材质及内部填色均未进入算法评分。")
    save(fig, path)


def plot_radar(path: Path, result: dict[str, Any]) -> None:
    labels = ["任务书功能", "关键关系", "流线代理", "运营完整", "面积适配"]
    values = [result["req_score"], result["relation_score"], result["circulation_score"], result["operation_score"], result["area"]["score"]]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values2 = values + values[:1]; angles2 = angles + angles[:1]
    fig = plt.figure(figsize=(16, 9), dpi=240, facecolor=WHITE)
    fig.text(0.055, 0.925, candidate_title(result), fontsize=22, fontweight="bold", color=NAVY, va="top")
    fig.text(0.055, 0.875, "任务书合规雷达：展示设计需求证据结构，不用单一总分遮蔽短板", fontsize=10.5, color=MUTED, va="top")
    ax = fig.add_axes([0.25, 0.12, 0.50, 0.70], projection="polar")
    ax.plot(angles2, values2, color=TEAL, linewidth=2.5)
    ax.fill(angles2, values2, color=TEAL, alpha=0.18)
    ax.set_xticks(angles, labels, fontsize=11, color=INK)
    ax.set_ylim(0, 1); ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8, color=MUTED)
    ax.grid(color=GRID)
    footer(fig, "座席数、场地轮廓及专项系统因候选CSV缺字段，不伪造成雷达分项。")
    save(fig, path)


def plot_contributions(path: Path, result: dict[str, Any]) -> None:
    fig, ax = paper_figure(candidate_title(result), "五维增强分与加权贡献：条形为原始增强分，圆点为加权贡献")
    labels = [DIM_LABELS[k] for k in DIMS]
    values = [result["enhanced"][k] for k in DIMS]
    contrib = [result["contributions"][k] for k in DIMS]
    y = np.arange(len(labels))
    ax.barh(y, values, color=[DIM_COLORS[k] for k in DIMS], height=0.56, alpha=0.88)
    ax.scatter(contrib, y, color=NAVY, s=90, zorder=3, label="加权贡献")
    ax.set_yticks(y, labels, fontsize=12); ax.invert_yaxis(); ax.set_xlim(0, 1.02)
    ax.set_xlabel("增强分 / 加权贡献")
    for yi, value, contribution in zip(y, values, contrib):
        ax.text(value + 0.015, yi, f"分 {value:.3f} | 贡献 {contribution:.3f}", va="center", fontsize=10, color=INK)
    clean_axis(ax); ax.legend(frameon=False, loc="lower right")
    weight_text = "、".join(f"{DIM_LABELS[key]}{BASE_WEIGHTS[key]:.0%}" for key in DIMS)
    footer(fig, f"综合={result['overall']:.3f}；基础权重：{weight_text}；面积门控={result['area_gate']:.3f}。")
    save(fig, path)


def plot_function_coverage(path: Path, result: dict[str, Any], profile: dict[str, Any]) -> None:
    functions = sorted(profile["required"], key=lambda f: (-profile["required"][f][1], f))
    required = [profile["required"][f][0] for f in functions]
    actual = [result["candidate_counts"].get(f, 0) for f in functions]
    y = np.arange(len(functions))
    fig, ax = paper_figure(candidate_title(result), "任务书功能数量覆盖：深色为候选节点数，轮廓线为任务书最低需求")
    ax.set_position([0.19, 0.14, 0.74, 0.70])
    ax.barh(y, actual, color=TEAL, height=0.55, label="候选节点数")
    ax.scatter(required, y, marker="|", s=420, linewidths=2.8, color=CORAL, label="任务书需求")
    ax.set_yticks(y, functions, fontsize=9.5); ax.invert_yaxis(); ax.set_xlabel("功能节点数量")
    clean_axis(ax); ax.legend(frameon=False, loc="lower right")
    footer(fig, f"功能满足度 {result['req_score']:.1%}；任务书新增功能也参与评价，避免只匹配目标CSV已有标签。")
    save(fig, path)


def plot_relation_check(path: Path, result: dict[str, Any], profile: dict[str, Any]) -> None:
    functions = sorted(profile["critical"], key=lambda f: (-profile["critical"][f][1], f))
    values = [result["relation_details"].get(f, 0.0) for f in functions]
    direct = [result["candidate_metrics"]["fop_function_counts"].get(f, 0) for f in functions]
    fig, ax = paper_figure(candidate_title(result), "关键功能与FOP外围缓冲根节点的联系核验")
    ax.set_position([0.19, 0.14, 0.74, 0.70])
    y = np.arange(len(functions))
    bars = ax.barh(y, values, color=[TEAL if v >= 0.99 else GOLD if v > 0 else CORAL for v in values], height=0.56)
    ax.set_yticks(y, functions, fontsize=10); ax.invert_yaxis(); ax.set_xlim(0, 1.10); ax.set_xlabel("关系满足度")
    for bar, v, count in zip(bars, values, direct):
        ax.text(v + 0.02, bar.get_y() + bar.get_height()/2, f"{v:.0%} | 直接联系 {count}", va="center", fontsize=9.5, color=INK)
    clean_axis(ax)
    footer(fig, "候选根节点按数据集定义解释为FOP Buffer代理；只读取edges_good.csv，不从平面视觉距离推断。")
    save(fig, path)


def plot_area_compare(path: Path, result: dict[str, Any], target: dict[str, Any]) -> None:
    target_areas = function_areas(target)
    candidate_areas = result["raw"]["function_details"]["candidate_function_areas"]
    functions = sorted(target_areas, key=lambda f: -target_areas[f])
    t = np.array([target_areas[f] for f in functions], dtype=float)
    c = np.array([candidate_areas.get(f, 0.0) for f in functions], dtype=float)
    x = np.arange(len(functions))
    fig, ax = paper_figure(candidate_title(result), "非FOP同功能面积对比（对数坐标）")
    width = 0.38
    ax.bar(x - width/2, t, width, color=NAVY, label="目标CSV")
    ax.bar(x + width/2, c, width, color=TEAL, label="候选CSV")
    ax.set_yscale("symlog", linthresh=1)

    ax.set_xticks(x, functions, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("面积（沿用CSV原单位）")
    clean_axis(ax, "y"); ax.legend(frameon=False)
    footer(fig, f"增强面积分 {result['area']['score']:.3f}；候选/目标相关面积倍率 {result['area']['ratio']:.2f}x；FOP面积已剔除。")
    save(fig, path)


def plot_flow_depth(path: Path, result: dict[str, Any], profile: dict[str, Any]) -> None:
    functions = sorted(profile["flow_depth"], key=lambda f: (-profile["flow_depth"][f][1], f))
    desired = [profile["flow_depth"][f][0] for f in functions]
    mapped_depths = min_depths_from_result(result)
    actual = [mapped_depths.get(f, np.nan) for f in functions]
    y = np.arange(len(functions))
    fig, ax = paper_figure(candidate_title(result), "流线短捷性代理：关键功能到FOP/缓冲根节点的最短层级")
    ax.set_position([0.19, 0.14, 0.74, 0.70])
    ax.scatter(desired, y, marker="|", s=420, linewidths=2.6, color=CORAL, label="任务书期望上限")
    for yi, value in zip(y, actual):
        if math.isfinite(value):
            ax.scatter(value, yi, s=90, color=TEAL, edgecolor=WHITE, linewidth=1, zorder=3)
            ax.plot([desired[yi], value], [yi, yi], color=GRID, linewidth=2)
        else:
            ax.text(max(desired)+0.4, yi, "缺失", color=CORAL, va="center", fontsize=9)
    ax.set_yticks(y, functions, fontsize=10); ax.invert_yaxis(); ax.set_xlabel("FOP最短层级（越小越直接）")
    ax.set_xlim(0.5, max([v for v in actual if math.isfinite(v)] + desired + [3]) + 0.8)
    clean_axis(ax); ax.legend(frameon=False)
    footer(fig, f"流线代理满足度 {result['circulation_score']:.1%}；真实人流交叉仍需完整平面和任务书流线图人工核验。")
    save(fig, path)


def plot_mapping_table(path: Path, result: dict[str, Any]) -> None:
    records = [r for r in result["raw"]["node_mapping_records"] if not r.get("is_fop")]
    records = records[:18]
    rows = []
    for rec in records:
        rows.append([str(rec.get("test_node_id", "")), str(rec.get("candidate_node_id", "未匹配")), str(rec.get("function", "")), f"{safe_float(rec.get('node_score')):.3f}", f"{safe_float(rec.get('area')):.3f}", f"{safe_float(rec.get('depth')):.3f}"])
    fig, ax = paper_figure(candidate_title(result), "同功能一对一节点映射明细：保留未匹配节点，不合并同名空间")
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=["目标节点", "候选节点", "功能", "节点分", "面积分", "层级分"], cellLoc="center", colLoc="center", bbox=[0, 0.02, 1, 0.94], colWidths=[0.11, 0.12, 0.32, 0.13, 0.13, 0.13])
    table.auto_set_font_size(False); table.set_fontsize(8.7)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor(GRID); cell.set_linewidth(0.5)
        if i == 0:
            cell.set_facecolor(NAVY); cell.get_text().set_color(WHITE); cell.get_text().set_weight("bold")
        elif i % 2 == 0:
            cell.set_facecolor(PALE)
    footer(fig, f"未匹配目标节点 {len(result['raw']['unmatched_test_nodes'])}；候选额外节点 {len(result['raw']['candidate_extra_nodes'])}。")
    save(fig, path)


def graph_positions(graph: dict[str, Any], x_offset: float) -> dict[str, tuple[float, float]]:
    G = nx.Graph()
    G.add_nodes_from(graph["nodes"])
    G.add_weighted_edges_from(graph["edges"])
    pos = nx.spring_layout(G, seed=20260813, k=1.05 / math.sqrt(max(len(G), 2)))
    xs = np.array([p[0] for p in pos.values()]); ys = np.array([p[1] for p in pos.values()])
    xscale = max(float(np.ptp(xs)), 1e-6); yscale = max(float(np.ptp(ys)), 1e-6)
    return {n: ((p[0]-float(xs.mean()))/xscale*2.8 + x_offset, (p[1]-float(ys.mean()))/yscale*4.4) for n,p in pos.items()}


def draw_topology_mapping(path: Path, result: dict[str, Any], target: dict[str, Any], candidate: dict[str, Any]) -> None:
    fig, ax = paper_figure(candidate_title(result), "目标CSV与候选CSV拓扑映射；算法布局仅表示关系，不代表建筑几何位置")
    tpos = graph_positions(target, -3.8); cpos = graph_positions(candidate, 3.8)
    for graph, pos, label in [(target, tpos, "目标"), (candidate, cpos, "候选")]:
        for u, v, w in graph["edges"]:
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#A9B7BF" if w == 1 else GOLD, linewidth=1.2 if w == 1 else 0.8, linestyle="-" if w == 1 else "--", alpha=0.75, zorder=1)
        for nid, (x, y) in pos.items():
            node = graph["nodes"][nid]
            function = node["function"]
            size = 115 + 14 * math.sqrt(max(safe_float(node.get("area")), 0.0))
            size = min(size, 900)
            ax.scatter(x, y, s=size, color=FUNCTION_COLORS.get(function, "#7A8D9B"), edgecolor=WHITE, linewidth=1.1, zorder=3)
            ax.text(x, y, str(nid), ha="center", va="center", color=WHITE, fontsize=7.5, fontweight="bold", zorder=4)
        ax.text(np.mean([p[0] for p in pos.values()]), 3.20, label, ha="center", fontsize=15, color=NAVY, fontweight="bold")
    for rec in result["raw"]["node_mapping_records"]:
        left = str(rec.get("test_node_id")); right = rec.get("candidate_node_id")
        if rec.get("is_fop") or right is None or left not in tpos or str(right) not in cpos:
            continue
        ax.plot([tpos[left][0], cpos[str(right)][0]], [tpos[left][1], cpos[str(right)][1]], color=TEAL, linewidth=0.55, alpha=0.36, zorder=0)
    ax.axis("off"); ax.set_xlim(-7.5, 7.5); ax.set_ylim(-3.2, 3.6)
    footer(fig, "节点大小按面积平方根缩放并设置上限；实线为FOP关系、虚线为局部关系、青绿色为一对一映射。")
    save(fig, path)


def plot_recommendation(path: Path, result: dict[str, Any], profile: dict[str, Any]) -> None:
    fig, ax = paper_figure(candidate_title(result), "面向建筑师的设计迁移结论：可借鉴内容、必须改造内容与不可由本轮证明内容")
    ax.axis("off")
    boxes = [
        (0.02, 0.57, 0.46, 0.34, LIGHT_TEAL, "优先借鉴", f"功能覆盖 {result['req_score']:.0%}\n关键关系 {result['relation_score']:.0%}\n适合研究：FOP周边功能组织、竞赛运行联系、核心层级"),
        (0.52, 0.57, 0.46, 0.34, "#FFF4DC", "条件改造", f"面积适配 {result['area']['score']:.0%}\n候选/目标相关面积 {result['area']['ratio']:.2f}x\n需结合任务书总建面、座席、疏散和结构体系重新校核"),
        (0.02, 0.10, 0.46, 0.34, LIGHT_CORAL, "主要风险", f"流线代理 {result['circulation_score']:.0%}\n未匹配目标节点 {len(result['raw']['unmatched_test_nodes'])}\n不能把拓扑相似等同于总平、消防、工艺或立面可直接复用"),
        (0.52, 0.10, 0.46, 0.34, "#EAF0F4", "待任务书/图纸复核", f"{profile['seats']:,}座、{profile['gross_area']:,}㎡、{profile['storeys']}\n场地轮廓、观众视线、消防疏散、设备与专项系统\norigin.png只作为人工平面复核"),
    ]
    for x, y, w, h, fill, heading, body in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018", transform=ax.transAxes, facecolor=fill, edgecolor="none")
        ax.add_patch(patch)
        ax.text(x+0.025, y+h-0.07, heading, transform=ax.transAxes, fontsize=14, fontweight="bold", color=NAVY, va="top")
        ax.text(x+0.025, y+h-0.15, body, transform=ax.transAxes, fontsize=10.2, color=INK, va="top", linespacing=1.6)
    footer(fig, f"原型可用性：{result['feasibility']}。该结论用于案例筛选，不替代建筑师对完整图纸和规范的审查。")
    save(fig, path)


RAW_TOPOLOGY_FILES = {
    "raw_topology_overlay.png": "node_with_edge_and_origin.png",
    "raw_topology.png": "node_with_edge_good.png",
}


def raw_topology_source(result: dict[str, Any], source_name: str) -> Path:
    return Path(result["candidate_directory"]) / source_name


def copy_raw_topology_evidence(folder: Path, result: dict[str, Any], info: dict[str, Any]) -> None:
    for target_name, source_name in RAW_TOPOLOGY_FILES.items():
        source = raw_topology_source(result, source_name)
        if source.is_file():
            shutil.copy2(source, folder / target_name)
            info[f"{target_name}来源"] = str(source)
            info[f"{target_name}哈希"] = hash_file(source)
        else:
            info[f"{target_name}来源"] = None
            info.setdefault("原始拓扑证据缺失", []).append(source_name)


def evidence_image(path: Path, max_size: tuple[int, int] = (1500, 900)) -> Image.Image | None:
    if not path.is_file():
        return None
    with Image.open(path) as source:
        image = source.convert("RGB")
        image.thumbnail(max_size, Image.Resampling.LANCZOS)
    return image


def show_evidence(axis: plt.Axes, path: Path, title: str) -> None:
    image = evidence_image(path)
    axis.set_title(title, fontsize=10.5, color=NAVY, fontweight="bold", pad=7)
    if image is None:
        axis.set_facecolor(PALE)
        axis.text(0.5, 0.5, f"缺少证据\n{path.name}", ha="center", va="center", color=CORAL, fontsize=10, transform=axis.transAxes)
    else:
        axis.imshow(image)
    axis.axis("off")


def draw_logic_graph_axis(axis: plt.Axes, graph: dict[str, Any], title: str) -> None:
    positions = graph_positions(graph, 0.0)
    for source, target, weight in graph["edges"]:
        axis.plot(
            [positions[source][0], positions[target][0]],
            [positions[source][1], positions[target][1]],
            color="#A9B7BF" if weight == 1 else GOLD,
            linewidth=1.25 if weight == 1 else 0.8,
            linestyle="-" if weight == 1 else "--",
            alpha=0.78,
            zorder=1,
        )
    max_area = max((safe_float(node.get("area")) for node in graph["nodes"].values()), default=1.0) or 1.0
    for node_id, (x, y) in positions.items():
        node = graph["nodes"][node_id]
        size = 125 + 540 * math.sqrt(max(safe_float(node.get("area")), 0.0) / max_area)
        axis.scatter(x, y, s=size, color=FUNCTION_COLORS.get(node["function"], "#7A8D9B"), edgecolor=WHITE, linewidth=1.2, zorder=3)
        axis.text(x, y, str(node_id), ha="center", va="center", color=WHITE, fontsize=7.5, fontweight="bold", zorder=4)
    axis.set_title(title, fontsize=10.5, color=NAVY, fontweight="bold", pad=7)
    axis.axis("off")


def plot_target_logic_graph(path: Path, case_name: str, target: dict[str, Any]) -> None:
    fig, ax = paper_figure(f"{case_name}｜目标CSV逻辑拓扑", "由nodes_good.csv与edges_good.csv生成；节点编号已统一规范化")
    draw_logic_graph_axis(ax, target, "功能节点—边关系")
    functions = list(dict.fromkeys(node["function"] for node in target["nodes"].values()))
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor=FUNCTION_COLORS.get(function, "#7A8D9B"), markeredgecolor=WHITE, markersize=9, label=function)
        for function in functions
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=min(len(handles), 6), frameon=False, fontsize=8)
    footer(fig, "该图只表达CSV关系与层级，不代表场地轮廓、平面坐标、入口方位或真实流线几何。")
    save(fig, path)


def build_raw_topology_dual_index(path: Path, case_name: str, top15: list[dict[str, Any]]) -> None:
    fig = plt.figure(figsize=(16, 9), dpi=240, facecolor=WHITE)
    fig.text(0.035, 0.958, "Top15 原图与原始拓扑双索引", fontsize=22, fontweight="bold", color=NAVY, va="top")
    fig.text(0.035, 0.918, "左：候选origin.png　右：候选文件夹node_with_edge_good.png｜统一排名与案例名称", fontsize=10.5, color=MUTED, va="top")
    fig.text(0.965, 0.952, f"{case_name}  |  RAW TOPOLOGY INDEX", fontsize=9.5, color=MUTED, ha="right", va="top")
    fig.add_artist(plt.Line2D([0.035, 0.965], [0.895, 0.895], transform=fig.transFigure, color=TEAL, linewidth=1.8))
    columns, rows = 5, 3
    left, right, bottom, top = 0.035, 0.965, 0.075, 0.875
    gap_x, gap_y = 0.010, 0.016
    cell_w = (right - left - gap_x * (columns - 1)) / columns
    cell_h = (top - bottom - gap_y * (rows - 1)) / rows
    for index, result in enumerate(top15):
        row, col = divmod(index, columns)
        x = left + col * (cell_w + gap_x)
        y = top - (row + 1) * cell_h - row * gap_y
        card = FancyBboxPatch((x, y), cell_w, cell_h, boxstyle="round,pad=0.004,rounding_size=0.006", transform=fig.transFigure, facecolor="#FBFCFD", edgecolor="#D9E3E8", linewidth=0.8, zorder=0)
        fig.add_artist(card)
        fig.text(x + 0.009, y + cell_h - 0.021, f"#{int(result['rank']):02d}  案例 {result['candidate_id']}", fontsize=9.3, fontweight="bold", color=NAVY, va="top")
        fig.text(x + 0.009, y + cell_h - 0.047, f"综合 {result['overall']:.3f} · 面积 {result['area']['ratio']:.2f}x", fontsize=7.5, color=INK, va="top")
        image_y = y + 0.014
        image_h = cell_h - 0.074
        origin_ax = fig.add_axes([x + 0.008, image_y, cell_w * 0.48, image_h], zorder=2)
        topo_ax = fig.add_axes([x + cell_w * 0.51, image_y, cell_w * 0.48 - 0.008, image_h], zorder=2)
        show_evidence(origin_ax, Path(result["origin"]), "原图")
        show_evidence(topo_ax, raw_topology_source(result, "node_with_edge_good.png"), "纯拓扑")
    fig.text(0.035, 0.030, "证据边界：原始拓扑图用于人工核验节点、边和空间分区，不进入正式五维得分；缺图必须作为证据缺口报告。", fontsize=8.2, color=CORAL, va="bottom")
    save(fig, path)


def diagnostic_text(result: dict[str, Any]) -> str:
    if result["area"]["ratio"] < 0.10:
        return "可借鉴：FOP外围功能关系与分流层级\n条件改造：按任务书规模重建面积、看台和交通组织\n不可直接推断：候选尺度严重不足，禁止直接放大为建筑原型"
    return "可借鉴：核心功能组织、关键邻接与局部拓扑\n条件改造：按任务书面积、容量、共享关系和专项系统重构\n不可直接推断：总平、消防、视线、结构与机电合规"


def build_top3_raw_diagnostic(path: Path, result: dict[str, Any], target: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(16, 9), dpi=240, facecolor=WHITE)
    fig.suptitle(f"#{int(result['rank']):02d}  案例 {result['candidate_id']}｜原始拓扑综合诊断", x=0.035, y=0.965, ha="left", fontsize=22, fontweight="bold", color=NAVY)
    fig.text(0.035, 0.920, f"综合 {result['overall']:.3f} · 任务书 {result['taskbook_score']:.3f} · {result['strong_class']} · {result['feasibility']}", fontsize=10.5, color=MUTED)
    grid = fig.add_gridspec(2, 3, left=0.035, right=0.965, top=0.875, bottom=0.075, hspace=0.28, wspace=0.18)
    target_ax = fig.add_subplot(grid[0, 0]); draw_logic_graph_axis(target_ax, target, "目标CSV逻辑拓扑（非空间坐标）")
    origin_ax = fig.add_subplot(grid[0, 1]); show_evidence(origin_ax, Path(result["origin"]), "候选 origin.png")
    overlay_ax = fig.add_subplot(grid[0, 2]); show_evidence(overlay_ax, raw_topology_source(result, "node_with_edge_and_origin.png"), "候选原始平面拓扑叠加")
    score_ax = fig.add_subplot(grid[1, 0])
    values = [result["taskbook_score"], *[result["enhanced"][key] for key in DIMS]]
    labels = ["任务书综合", *[DIM_LABELS[key] for key in DIMS]]
    colors = [TEAL, *[DIM_COLORS[key] for key in DIMS]]
    score_ax.barh(np.arange(len(values)), values, color=colors, height=0.58)
    score_ax.set_yticks([]); score_ax.set_xlim(-0.38, 1.05); score_ax.set_xticks(np.linspace(0, 1, 6)); score_ax.invert_yaxis(); clean_axis(score_ax)
    for idx, (label, value) in enumerate(zip(labels, values)):
        score_ax.text(-0.36, idx, label, va="center", fontsize=8.7, color=INK)
        score_ax.text(min(value + 0.02, 0.98), idx, f"{value:.3f}", va="center", fontsize=8.5, color=INK)
    score_ax.set_title("五维评分、权重与匹配解释", fontsize=10.5, color=NAVY, fontweight="bold")
    topo_ax = fig.add_subplot(grid[1, 1]); show_evidence(topo_ax, raw_topology_source(result, "node_with_edge_good.png"), "候选纯拓扑证据")
    note_ax = fig.add_subplot(grid[1, 2]); note_ax.axis("off")
    note_ax.text(0.0, 0.96, "证据统计与建筑设计优先级", fontsize=11.5, fontweight="bold", color=NAVY, va="top")
    note_ax.text(0.0, 0.82, f"功能满足 {result['req_score']:.0%}\n关键关系 {result['relation_score']:.0%}\n流线代理 {result['circulation_score']:.0%}\n面积倍率 {result['area']['ratio']:.2f}x\n未匹配目标节点 {len(result['raw']['unmatched_test_nodes'])}", fontsize=9.5, color=INK, va="top", linespacing=1.55)
    note_ax.text(0.0, 0.43, diagnostic_text(result), fontsize=9.5, color=INK, va="top", linespacing=1.65)
    fig.text(0.035, 0.030, "原始拓扑证据来自候选案例文件夹；颜色、文字、材质及内部填色不参与正式评分。目标逻辑图不代表场地轮廓。", fontsize=8.2, color=MUTED)
    save(fig, path)


def build_scenario_topology_plate(path: Path, letter: str, scenario: dict[str, Any], results: list[dict[str, Any]]) -> None:
    lookup = {result["candidate_id"]: result for result in results}
    items = scenario["items"][:3]
    fig = plt.figure(figsize=(16, 9), dpi=240, facecolor=WHITE)
    fig.suptitle(f"{letter}场景｜{LETTERS.get(letter, scenario['focus'])}｜Top3原图与原始拓扑综合对照", x=0.035, y=0.965, ha="left", fontsize=21, fontweight="bold", color=NAVY)
    fig.text(0.035, 0.920, "只在基准Top15内重排；主导维度55%，其余45%按基础权重比例分配，并继续应用面积门控", fontsize=10.2, color=MUTED)
    grid = fig.add_gridspec(3, 3, left=0.035, right=0.965, top=0.865, bottom=0.095, hspace=0.28, wspace=0.14)
    for column, item in enumerate(items):
        result = lookup[str(item["candidate_id"])]
        origin_ax = fig.add_subplot(grid[0, column]); show_evidence(origin_ax, Path(result["origin"]), f"场景#{int(item['rank']):02d} 案例{result['candidate_id']}｜场景分{safe_float(item['score']):.3f}")
        overlay_ax = fig.add_subplot(grid[1, column]); show_evidence(overlay_ax, raw_topology_source(result, "node_with_edge_and_origin.png"), "原始平面拓扑叠加")
        topology_ax = fig.add_subplot(grid[2, column]); show_evidence(topology_ax, raw_topology_source(result, "node_with_edge_good.png"), f"纯拓扑｜基准综合{result['overall']:.3f}｜面积{result['area']['ratio']:.2f}x")
    fig.text(0.035, 0.035, "A–E是设计检索视角，不是优劣等级。场景领先不能解除面积、容量、场地、消防、视线及专项系统的人工复核。", fontsize=8.4, color=CORAL)
    save(fig, path)


def make_candidate_sets(paths: dict[str, Path], profile: dict[str, Any], target: dict[str, Any], results: list[dict[str, Any]], graphs: dict[str, dict[str, Any]], scenarios: dict[str, Any]) -> None:
    top15_case_root = paths["top15"] / "Top15匹配案例"
    if top15_case_root.exists() and top15_case_root.resolve().is_relative_to(OUTPUT_ROOT.resolve()):
        shutil.rmtree(top15_case_root)
    for stale in paths["top3"].glob("Rank*_案例*"):
        if stale.is_dir() and stale.resolve().is_relative_to(OUTPUT_ROOT.resolve()):
            shutil.rmtree(stale)
    top15_index = []
    for result in results[:15]:
        folder = paths["top15"] / "Top15匹配案例" / f"Rank{result['rank']:02d}_案例{result['candidate_id']}"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(result["origin"], folder / "origin.png")
        info = compact_result(result)
        info["origin.png来源"] = result["origin"]
        info["taskbook"] = str(TARGET_ROOT / paths["base"].name / profile["taskbook"])
        copy_raw_topology_evidence(folder, result, info)
        (folder / "案例信息.json").write_text(json.dumps(serializable(info), ensure_ascii=False, indent=2), encoding="utf-8")
        plot_radar(folder / "01_任务书合规雷达.png", result)
        plot_contributions(folder / "02_五维增强得分与贡献.png", result)
        plot_function_coverage(folder / "03_任务书功能覆盖.png", result, profile)
        plot_relation_check(folder / "04_关键功能关系核验.png", result, profile)
        plot_area_compare(folder / "05_非FOP功能面积适配.png", result, target)
        plot_recommendation(folder / "06_建筑设计迁移建议.png", result, profile)
        top15_index.append({"排名": result["rank"], "案例名称": result["candidate_id"], "综合匹配度": result["overall"], "任务书符合度": result["taskbook_score"], "原型可用性": result["feasibility"], "origin.png": str(folder / "origin.png"), "多角度PNG数量": 6})
    write_csv(paths["top15"] / "Top15_案例名称与原图索引.csv", top15_index)
    top3_index = []
    top3_mapping_rows: list[dict[str, Any]] = []
    for result in results[:3]:
        folder = paths["top3"] / f"Rank{result['rank']:02d}_案例{result['candidate_id']}"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(result["origin"], folder / "origin.png")
        info = compact_result(result)
        info["origin.png来源"] = result["origin"]
        copy_raw_topology_evidence(folder, result, info)
        (folder / "案例信息.json").write_text(json.dumps(serializable(info), ensure_ascii=False, indent=2), encoding="utf-8")
        plot_mapping_table(folder / "01_节点映射.png", result)
        plot_contributions(folder / "02_内部逻辑与五维贡献.png", result)
        draw_topology_mapping(folder / "03_拓扑映射.png", result, target, graphs[result["candidate_id"]])
        plot_origin_review(folder / "04_图像复核.png", result, profile)
        plot_area_compare(folder / "05_功能面积对比.png", result, target)
        plot_radar(folder / "06_任务书合规矩阵.png", result)
        plot_flow_depth(folder / "07_流线与关键关系.png", result, profile)
        plot_recommendation(folder / "08_综合结论.png", result, profile)
        build_top3_raw_diagnostic(folder / "09_原始拓扑综合诊断.png", result, target)
        for mapping in result["raw"]["node_mapping_records"]:
            top3_mapping_rows.append({"排名": result["rank"], "案例名称": result["candidate_id"], **mapping})
        top3_index.append({"排名": result["rank"], "案例名称": result["candidate_id"], "综合匹配度": result["overall"], "任务书符合度": result["taskbook_score"], "原型可用性": result["feasibility"], "origin.png": str(folder / "origin.png"), "独立分析PNG数量": 9})
    write_csv(paths["top3"] / "Top3_案例名称与原图索引.csv", top3_index)
    write_csv(paths["top3"] / "Top3_节点映射明细.csv", top3_mapping_rows)
    build_unified_index(paths["top15"] / "11_Top15_origin及案例名称统一索引.png", paths["base"].name, results[:15])
    plot_target_logic_graph(paths["top15"] / "12_目标CSV逻辑拓扑图.png", paths["base"].name, target)
    build_raw_topology_dual_index(paths["top15"] / "13_Top15原图与原始拓扑双索引.png", paths["base"].name, results[:15])
    for offset, letter in enumerate("ABCDE", 14):
        build_scenario_topology_plate(paths["top15"] / f"{offset:02d}_{letter}场景Top3原图与原始拓扑综合对照.png", letter, scenarios[letter], results[:15])


def run_case(case_name: str, profile: dict[str, Any]) -> dict[str, Any]:
    paths = setup_case(case_name)
    target_dir = TARGET_ROOT / case_name
    candidate_root = CANDIDATE_PARENT / profile["candidate"]
    target = gm.graph_from_directory(target_dir)
    results: list[dict[str, Any]] = []
    graphs: dict[str, dict[str, Any]] = {}
    skipped: list[dict[str, str]] = []
    for directory in sorted((p for p in candidate_root.iterdir() if p.is_dir()), key=lambda p: natural_key(p.name)):
        if not all((directory / name).is_file() for name in ["nodes_good.csv", "edges_good.csv", "origin.png"]):
            skipped.append({"candidate": directory.name, "reason": "缺少nodes/edges/origin"})
            continue
        try:
            graph = gm.graph_from_directory(directory)
            result = score_candidate(target, graph, profile)
            results.append(result)
            graphs[directory.name] = graph
        except Exception as exc:
            skipped.append({"candidate": directory.name, "reason": str(exc)})
    rank_results(results)
    perturbation_stability(results)
    scenarios = scenario_rankings(results[:15])
    write_case_data(paths, case_name, profile, target, results, scenarios, skipped)
    plot_global_figures(paths, profile, target, results, scenarios)
    make_candidate_sets(paths, profile, target, results, graphs, scenarios)
    print(json.dumps({"case": case_name, "candidates": len(results), "skipped": len(skipped), "top1": results[0]["candidate_id"], "score": results[0]["overall"], "taskbook": results[0]["taskbook_score"]}, ensure_ascii=False), flush=True)
    return {"case": case_name, "top1": results[0]["candidate_id"], "score": results[0]["overall"], "taskbook": results[0]["taskbook_score"], "top15": [compact_result(r) for r in results[:15]], "scenarios": scenarios}


def adapt_profile(profile: dict[str, Any], candidate_root: Path) -> dict[str, Any]:
    project = profile.get("project", {})
    evidence = profile.get("requirements_evidence", [])
    return {
        "candidate": candidate_root.name,
        "short": project.get("name", ""),
        "scope": project.get("target_scope", "未注明"),
        "taskbook": Path(str(project.get("taskbook_path", "任务书未指定.docx"))).name,
        "gross_area": safe_float(project.get("gross_area_m2")),
        "above_area": safe_float(project.get("above_area_m2")),
        "below_area": safe_float(project.get("below_area_m2")),
        "seats": int(safe_float(project.get("seats"))),
        "storeys": project.get("storeys", "未注明"),
        "project_type": project.get("project_type", "场馆"),
        "site_outline": project.get("site_outline_status", "未说明"),
        "semantics": profile.get("semantics", {}),
        "required": {function: (int(spec["min_nodes"]), safe_float(spec["weight"])) for function, spec in profile.get("required_functions", {}).items()},
        "critical": {function: (int(spec["min_direct"]), safe_float(spec["weight"])) for function, spec in profile.get("critical_root_relations", {}).items()},
        "flow_depth": {function: (int(spec["max_depth"]), safe_float(spec["weight"])) for function, spec in profile.get("flow_depth_requirements", {}).items()},
        "requirements": [(item.get("category", ""), item.get("requirement", ""), item.get("constraint", ""), item.get("source", ""), item.get("scoring_note") or item.get("computability", "")) for item in evidence],
    }


def inflate_result(record: dict[str, Any]) -> dict[str, Any]:
    result = dict(record)
    result["raw"] = {
        "dimensions": record.get("raw_dimensions", {}),
        "function_details": record.get("raw_function_details", {}),
        "topology_details": record.get("raw_topology_details", {}),
        "area_details": record.get("raw_area_details", {}),
        "global_details": record.get("raw_global_details", {}),
        "node_mapping_records": record.get("node_mapping_records", []),
        "unmatched_test_nodes": record.get("unmatched_test_nodes", []),
        "candidate_extra_nodes": record.get("candidate_extra_nodes", []),
    }
    return result


def compact_origin_for_index(path: Path) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert("RGB")
        image.thumbnail((960, 560), Image.Resampling.LANCZOS)
    background = Image.new("RGB", image.size, "white")
    difference = ImageOps.grayscale(ImageChops.difference(image, background))
    difference = difference.point(lambda value: 255 if value > 12 else 0)
    bbox = difference.getbbox()
    return image.crop(bbox) if bbox else image


def build_unified_index(path: Path, case_name: str, top15: list[dict[str, Any]]) -> None:
    fig = plt.figure(figsize=(16, 9), dpi=240, facecolor=WHITE)
    fig.text(0.035, 0.958, "Top15 案例原图统一索引", fontsize=22, fontweight="bold", color=NAVY, va="top")
    fig.text(0.035, 0.918, "候选 origin.png｜按当前任务书驱动排名统一定位（原图不参与算法评分）", fontsize=10.5, color=MUTED, va="top")
    fig.text(0.965, 0.952, f"{case_name}  |  TOP15 INDEX", fontsize=9.5, color=MUTED, ha="right", va="top")
    fig.add_artist(plt.Line2D([0.035, 0.965], [0.895, 0.895], transform=fig.transFigure, color=TEAL, linewidth=1.8))
    columns, rows = 5, 3
    left, right, bottom, top = 0.035, 0.965, 0.090, 0.875
    gap_x, gap_y = 0.010, 0.018
    cell_w = (right - left - gap_x * (columns - 1)) / columns
    cell_h = (top - bottom - gap_y * (rows - 1)) / rows
    for index, result in enumerate(top15):
        row, col = divmod(index, columns)
        x = left + col * (cell_w + gap_x)
        y = top - (row + 1) * cell_h - row * gap_y
        card = FancyBboxPatch((x, y), cell_w, cell_h, boxstyle="round,pad=0.004,rounding_size=0.006", transform=fig.transFigure, facecolor="#FBFCFD", edgecolor="#D9E3E8", linewidth=0.8, zorder=0)
        fig.add_artist(card)
        fig.text(x + 0.010, y + cell_h - 0.023, f"#{int(result['rank']):02d}", fontsize=11.5, fontweight="bold", color=TEAL, va="top")
        fig.text(x + 0.044, y + cell_h - 0.023, f"案例名称：{result['candidate_id']}", fontsize=10.5, fontweight="bold", color=NAVY, va="top")
        fig.text(x + 0.010, y + cell_h - 0.050, f"综合 {result['overall']:.3f}  ·  {result['strong_class']}", fontsize=8.4, color=INK, va="top")
        axis = fig.add_axes([x + 0.012, y + 0.014, cell_w - 0.024, cell_h - 0.080], zorder=2)
        axis.imshow(compact_origin_for_index(Path(result["origin"])))
        axis.axis("off")
    fig.text(0.035, 0.038, "索引说明：排名、案例名称与综合分对应01数据表；颜色、文字、材质、图例及内部填色不进入评分。面积比较遵循任务书画像中的根节点语义。", fontsize=8.3, color=CORAL, va="bottom")
    fig.text(0.965, 0.038, f"TASKBOOK-LED VENUE MATCHING | {date.today().isoformat()}", fontsize=8, color="#9AA9B3", ha="right", va="bottom")
    save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="渲染任务书驱动图匹配Top3/Top15独立分析PNG")
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    args = parser.parse_args()
    case_dir = args.result_dir.resolve()
    target_dir = args.target_dir.resolve()
    candidate_root = args.candidate_root.resolve()
    payload = json.loads((case_dir / "01_Top15强匹配数据" / "匹配结果与任务书证据.json").read_text(encoding="utf-8"))
    profile = adapt_profile(payload["profile"], candidate_root)
    results = [inflate_result(record) for record in payload["top15"]]
    scenarios = payload["scenarios"]
    if len(results) != 15:
        raise ValueError(f"渲染要求Top15恰好15个候选，当前{len(results)}个")
    global OUTPUT_ROOT, TARGET_ROOT, CANDIDATE_PARENT, BASE_WEIGHTS
    OUTPUT_ROOT = case_dir.parent
    TARGET_ROOT = target_dir.parent
    CANDIDATE_PARENT = candidate_root.parent
    BASE_WEIGHTS = {key: safe_float(payload["weights"][key]) for key in DIMS}
    paths = {
        "base": case_dir, "data": case_dir / "01_Top15强匹配数据", "top3": case_dir / "02_Top3重点详细分析图",
        "top15": case_dir / "03_Top15综合分析图", "ae": case_dir / "04_A-E单项权值放大分类汇总",
        "strong": case_dir / "05_Top15带权值强分类汇总",
    }
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)
    configure_style()
    target = gm.graph_from_directory(target_dir)
    graphs = {result["candidate_id"]: gm.graph_from_directory(Path(result["candidate_directory"])) for result in results}
    plot_global_figures(paths, profile, target, results, scenarios)
    make_candidate_sets(paths, profile, target, results, graphs, scenarios)
    print(json.dumps({"result_dir": str(case_dir), "top3_independent_png": 28, "top15_candidate_png": 90, "top15_global_png": 18}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
