#!/usr/bin/env python3
"""Extract a DOCX taskbook into lossless JSON for architectural interpretation."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from docx import Document


NUMBER_PATTERNS = {
    "area_m2": re.compile(r"(?P<value>\d[\d,]*(?:\.\d+)?)\s*(?:㎡|m2|m²|平方米)", re.I),
    "seats": re.compile(r"(?P<value>\d[\d,]*)\s*(?:座|席|seats?)", re.I),
    "storeys": re.compile(r"(?P<value>\d+)\s*(?:层|F\b)", re.I),
    "hectares": re.compile(r"(?P<value>\d[\d,]*(?:\.\d+)?)\s*(?:ha|公顷)", re.I),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def paragraph_record(index: int, paragraph) -> dict[str, Any]:
    return {
        "index": index,
        "style": paragraph.style.name if paragraph.style else "",
        "text": paragraph.text.strip(),
    }


def table_record(index: int, table) -> dict[str, Any]:
    rows = []
    for row_index, row in enumerate(table.rows):
        rows.append({
            "row": row_index,
            "cells": [cell.text.strip() for cell in row.cells],
        })
    return {"index": index, "rows": rows}


def numeric_mentions(text_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mentions: list[dict[str, Any]] = []
    for block in text_blocks:
        text = str(block.get("text", ""))
        for kind, pattern in NUMBER_PATTERNS.items():
            for match in pattern.finditer(text):
                mentions.append({
                    "kind": kind,
                    "value": match.group("value").replace(",", ""),
                    "text": text,
                    "source": block.get("source", ""),
                })
    return mentions


def extract_docx(path: Path) -> dict[str, Any]:
    document = Document(path)
    paragraphs = [paragraph_record(i, p) for i, p in enumerate(document.paragraphs) if p.text.strip()]
    tables = [table_record(i, table) for i, table in enumerate(document.tables)]
    blocks = [
        {"source": f"paragraph:{item['index']}", "text": item["text"]}
        for item in paragraphs
    ]
    for table in tables:
        for row in table["rows"]:
            blocks.append({
                "source": f"table:{table['index']}:row:{row['row']}",
                "text": " | ".join(row["cells"]),
            })
    with zipfile.ZipFile(path) as archive:
        media = [
            {"name": name, "bytes": archive.getinfo(name).file_size}
            for name in archive.namelist()
            if name.startswith("word/media/")
        ]
    return {
        "source": str(path.resolve()),
        "sha256": sha256(path),
        "paragraph_count": len(paragraphs),
        "table_count": len(tables),
        "paragraphs": paragraphs,
        "tables": tables,
        "media": media,
        "numeric_mentions": numeric_mentions(blocks),
        "interpretation_note": (
            "本文件只做无损结构提取。必须完整阅读段落和表格后，按taskbook-profile-schema.md建立评分画像。"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="将设计任务书DOCX提取为可审计JSON")
    parser.add_argument("--input", type=Path, required=True, help="任务书DOCX")
    parser.add_argument("--output", type=Path, required=True, help="输出JSON")
    args = parser.parse_args()
    source = args.input.resolve()
    if not source.is_file() or source.suffix.lower() != ".docx":
        parser.error("--input 必须是存在的DOCX文件")
    payload = extract_docx(source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "paragraphs": payload["paragraph_count"], "tables": payload["table_count"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
