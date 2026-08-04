"""Extract and compare venue outer boundaries without using plan colours or labels."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _read_image(path: Path, max_dimension: int = 1600) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取外形边界来源图：{path}")
    height, width = image.shape[:2]
    if max(height, width) > max_dimension:
        scale = max_dimension / max(height, width)
        image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return image


def _normalise_mask(mask: np.ndarray, size: int = 256) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if not len(xs):
        raise ValueError("未找到可用的场馆外形边界")
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height, width = crop.shape
    side = max(height, width)
    canvas = np.zeros((side, side), dtype=np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    canvas[top:top + height, left:left + width] = crop
    margin = max(4, round(size * 0.06))
    inner = size - 2 * margin
    resized = cv2.resize(canvas, (inner, inner), interpolation=cv2.INTER_NEAREST)
    normalised = np.zeros((size, size), dtype=np.uint8)
    normalised[margin:margin + inner, margin:margin + inner] = resized
    return normalised


def _radial_signature(contour: np.ndarray, bins: int = 128) -> np.ndarray:
    moments = cv2.moments(contour)
    if abs(moments["m00"]) < 1e-9:
        center = contour.reshape(-1, 2).mean(axis=0)
    else:
        center = np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]])
    points = contour.reshape(-1, 2).astype(float)
    offsets = points - center
    angles = (np.arctan2(offsets[:, 1], offsets[:, 0]) + 2 * np.pi) % (2 * np.pi)
    radii = np.linalg.norm(offsets, axis=1)
    indices = np.minimum((angles / (2 * np.pi) * bins).astype(int), bins - 1)
    signature = np.zeros(bins, dtype=float)
    for index, radius in zip(indices, radii):
        signature[index] = max(signature[index], radius)
    missing = signature == 0
    if np.any(missing):
        known = np.where(~missing)[0]
        if len(known):
            signature[missing] = np.interp(np.where(missing)[0], known, signature[known], period=bins)
    mean = signature.mean()
    return signature / mean if mean > 0 else signature


def _ratio_similarity(left: float, right: float) -> float:
    if left <= 0 or right <= 0:
        return 0.0
    return float(math.exp(-abs(math.log(left / right))))


def extract_outer_boundary(image_path: Path, mask_size: int = 256) -> dict[str, Any]:
    """Return the largest external plan contour and shape-only descriptors.

    The mask only distinguishes background from drawn plan content.  It does not
    interpret colours, text or interior functional regions.
    """
    image = _read_image(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    foreground = ((gray < 245) | (saturation > 22)).astype(np.uint8) * 255
    kernel_size = max(3, 2 * round(max(image.shape[:2]) / 600) + 1)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    cleaned = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("外形边界提取失败：未检测到任何外部轮廓")
    contour = max(contours, key=cv2.contourArea)
    contour_area = float(cv2.contourArea(contour))
    image_area = float(image.shape[0] * image.shape[1])
    if contour_area / image_area < 0.002:
        raise ValueError("外形边界提取失败：最大外轮廓占图面积过小")
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    normalised_mask = _normalise_mask(mask, mask_size)
    normalised_contours, _ = cv2.findContours(normalised_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    normalised_contour = max(normalised_contours, key=cv2.contourArea)
    x, y, width, height = cv2.boundingRect(contour)
    perimeter = float(cv2.arcLength(contour, True))
    approximation = cv2.approxPolyDP(contour, 0.012 * perimeter, True)
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    bbox_area = float(width * height)
    hu = cv2.HuMoments(cv2.moments(normalised_contour)).flatten()
    hu_log = [-math.copysign(math.log10(max(abs(value), 1e-30)), value) for value in hu]
    compactness = 4 * math.pi * contour_area / (perimeter * perimeter) if perimeter else 0.0
    return {
        "source_path": str(image_path),
        "mask": normalised_mask,
        "contour": normalised_contour,
        "radial_signature": _radial_signature(normalised_contour),
        "metrics": {
            "source_width": int(image.shape[1]),
            "source_height": int(image.shape[0]),
            "contour_area_ratio": contour_area / image_area,
            "bbox_aspect_ratio": width / height if height else 0.0,
            "extent": contour_area / bbox_area if bbox_area else 0.0,
            "solidity": contour_area / hull_area if hull_area else 0.0,
            "compactness": compactness,
            "perimeter_area_ratio": perimeter / math.sqrt(max(contour_area, 1.0)),
            "approx_corner_count": int(len(approximation)),
            "hu_log": hu_log,
            "extraction_quality": "usable",
        },
    }


def _mask_variants(mask: np.ndarray) -> list[tuple[str, np.ndarray]]:
    variants: list[tuple[str, np.ndarray]] = []
    for flip_name, source in (("原始", mask), ("水平镜像", np.fliplr(mask))):
        for turn in range(4):
            variants.append((f"{flip_name}_{turn * 90}度", np.rot90(source, turn).copy()))
    return variants


def _radial_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_centered = left - left.mean()
    right_centered = right - right.mean()
    denominator = np.linalg.norm(left_centered) * np.linalg.norm(right_centered)
    if denominator <= 1e-9:
        return 1.0
    best = -1.0
    for shift in range(len(right_centered)):
        best = max(best, float(np.dot(left_centered, np.roll(right_centered, shift)) / denominator))
    return float(np.clip((best + 1.0) / 2.0, 0.0, 1.0))


def compare_outer_boundaries(target: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Calculate transparent external-boundary similarity without image texture scoring."""
    target_mask = target["mask"] > 0
    best_iou, best_dice, transform_name, best_mask = -1.0, 0.0, "", None
    for name, variant in _mask_variants(candidate["mask"]):
        candidate_mask = variant > 0
        intersection = np.logical_and(target_mask, candidate_mask).sum()
        union = np.logical_or(target_mask, candidate_mask).sum()
        iou = float(intersection / union) if union else 0.0
        dice = float(2 * intersection / (target_mask.sum() + candidate_mask.sum())) if target_mask.sum() + candidate_mask.sum() else 0.0
        if iou > best_iou:
            best_iou, best_dice, transform_name, best_mask = iou, dice, name, variant
    assert best_mask is not None
    contour_list, _ = cv2.findContours(best_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    aligned_contour = max(contour_list, key=cv2.contourArea)
    raw_match = float(cv2.matchShapes(target["contour"], aligned_contour, cv2.CONTOURS_MATCH_I1, 0.0))
    contour_similarity = float(math.exp(-2.5 * raw_match))
    radial_similarity = _radial_similarity(target["radial_signature"], candidate["radial_signature"])
    target_metrics, candidate_metrics = target["metrics"], candidate["metrics"]
    geometry_parts = {
        "aspect_ratio_similarity": _ratio_similarity(target_metrics["bbox_aspect_ratio"], candidate_metrics["bbox_aspect_ratio"]),
        "compactness_similarity": _ratio_similarity(max(target_metrics["compactness"], 1e-6), max(candidate_metrics["compactness"], 1e-6)),
        "solidity_similarity": _ratio_similarity(max(target_metrics["solidity"], 1e-6), max(candidate_metrics["solidity"], 1e-6)),
        "extent_similarity": _ratio_similarity(max(target_metrics["extent"], 1e-6), max(candidate_metrics["extent"], 1e-6)),
        "corner_count_similarity": _ratio_similarity(float(target_metrics["approx_corner_count"]), float(candidate_metrics["approx_corner_count"])),
    }
    geometry_similarity = float(np.average(list(geometry_parts.values()), weights=[0.30, 0.20, 0.20, 0.15, 0.15]))
    unconstrained_score = 0.38 * best_iou + 0.22 * contour_similarity + 0.20 * radial_similarity + 0.20 * geometry_similarity
    weakest_evidence = min(best_iou, contour_similarity, geometry_similarity)
    confidence_gate = 0.55 + 0.45 * weakest_evidence
    score = unconstrained_score * confidence_gate
    return {
        "boundary_score": score,
        "mask_iou": best_iou,
        "mask_dice": best_dice,
        "contour_similarity": contour_similarity,
        "radial_similarity": radial_similarity,
        "geometry_similarity": geometry_similarity,
        "unconstrained_boundary_score": unconstrained_score,
        "confidence_gate": confidence_gate,
        "contour_match_distance": raw_match,
        "best_alignment": transform_name,
        **geometry_parts,
    }


def mask_for_display(shape: dict[str, Any]) -> np.ndarray:
    """Return a white-background RGB mask suitable for figures and reports."""
    mask = shape["mask"] > 0
    image = np.full((*mask.shape, 3), 255, dtype=np.uint8)
    image[mask] = np.array([30, 92, 133], dtype=np.uint8)
    contours, _ = cv2.findContours(shape["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(image, contours, -1, (20, 48, 76), thickness=2)
    return image
