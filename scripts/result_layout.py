"""Canonical five-folder layout for taskbook-led graph-match deliverables."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ResultLayout:
    """A self-contained result folder named exactly after the target case."""

    case_dir: Path

    @property
    def match_data(self) -> Path:
        return self.case_dir / "01_Top15强匹配数据"

    @property
    def top3_visuals(self) -> Path:
        return self.case_dir / "02_Top3重点详细分析图"

    @property
    def top15_visuals(self) -> Path:
        return self.case_dir / "03_Top15综合分析图"

    @property
    def ae_report(self) -> Path:
        return self.case_dir / "04_A-E单项权值放大分类汇总"

    @property
    def strong_report(self) -> Path:
        return self.case_dir / "05_Top15带权值强分类汇总"

    # Backward-compatible aliases for legacy renderers. New taskbook-led code
    # must use the explicit properties above.
    @property
    def figures(self) -> Path:
        return self.top15_visuals

    @property
    def reports(self) -> Path:
        return self.strong_report

    @property
    def word_assets(self) -> Path:
        return self.strong_report / "Word内嵌图件"

    def create(self) -> None:
        for directory in (
            self.match_data,
            self.top3_visuals,
            self.top15_visuals,
            self.ae_report,
            self.strong_report,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def new_layout(output_root: Path, target_dir: Path, allow_existing: bool = False) -> ResultLayout:
    """Create a taskbook-led result layout without silently overwriting work."""
    layout = ResultLayout(output_root / target_dir.name)
    if layout.case_dir.exists() and any(layout.case_dir.iterdir()) and not allow_existing:
        raise FileExistsError(f"目标案例结果目录已存在且非空：{layout.case_dir}")
    layout.create()
    return layout


def existing_layout(result_dir: Path) -> ResultLayout:
    """Return an existing target-case layout without changing it."""
    return ResultLayout(result_dir)
