"""Canonical folder layout for graph-match deliverables."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ResultLayout:
    """A self-contained result folder named only after the target case."""

    case_dir: Path

    @property
    def match_data(self) -> Path:
        return self.case_dir / "01_匹配数据"

    @property
    def figures(self) -> Path:
        return self.case_dir / "02_分析图"

    @property
    def top3_visuals(self) -> Path:
        return self.case_dir / "03_Top3深度分析"

    @property
    def reports(self) -> Path:
        return self.case_dir / "04_分析报告"

    @property
    def word_assets(self) -> Path:
        return self.reports / "Top10_报告图件"

    def create(self) -> None:
        for directory in (self.match_data, self.figures, self.top3_visuals, self.reports):
            directory.mkdir(parents=True, exist_ok=True)


def new_layout(output_root: Path, target_dir: Path) -> ResultLayout:
    """Create a new result layout, with the case folder named after target_dir."""
    layout = ResultLayout(output_root / target_dir.name)
    if layout.case_dir.exists() and any(layout.case_dir.iterdir()):
        raise FileExistsError(f"目标案例结果目录已存在且非空，为避免覆盖已停止：{layout.case_dir}")
    layout.create()
    return layout


def existing_layout(result_dir: Path) -> ResultLayout:
    """Return an existing target-case layout without creating or changing it."""
    return ResultLayout(result_dir)
