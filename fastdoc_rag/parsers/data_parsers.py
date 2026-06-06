"""Parsers for data and text formats — XLSX, CSV, JSON, TXT, Markdown.

Lightweight parsers using stdlib + pandas where needed.
"""

from __future__ import annotations

import json
import logging
import os
from typing import List

from fastdoc_rag.elements import (
    CodeSnippet,
    Element,
    ElementMetadata,
    NarrativeText,
    Table,
    Title,
)

logger = logging.getLogger("fastdoc_rag")


# ── XLSX ──────────────────────────────────────────────────────────

def parse_xlsx(file_path: str) -> List[Element]:
    """Parse Excel spreadsheet. Each sheet → section with title + table.

    Requires: pip install openpyxl
    """
    try:
        import openpyxl
    except ImportError:
        raise ImportError("openpyxl required for XLSX parsing. Install: pip install openpyxl")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info("Parsing XLSX: %s", file_path)
    wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
    filename = os.path.basename(file_path)
    elements: List[Element] = []

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]

        meta = ElementMetadata(
            filename=filename,
            filetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            detection_origin="openpyxl",
        )
        meta.extra["sheet_name"] = sheet_name

        # Sheet name as title
        elements.append(Title(text=sheet_name, metadata=meta))

        # Read data
        data = []
        for row in ws.iter_rows(values_only=True):
            row_data = [str(cell) if cell is not None else "" for cell in row]
            if any(cell.strip() for cell in row_data):
                data.append(row_data)

        if data:
            elements.append(Table(data=data, metadata=meta))

    wb.close()
    logger.info("Parsed %d elements from XLSX (%d sheets)", len(elements), len(wb.sheetnames))
    return elements


# ── CSV ───────────────────────────────────────────────────────────

def parse_csv(file_path: str, delimiter: str = ",") -> List[Element]:
    """Parse CSV/TSV file as a single table element."""
    import csv

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info("Parsing CSV: %s", file_path)
    filename = os.path.basename(file_path)

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f, delimiter=delimiter)
        data = [row for row in reader if any(cell.strip() for cell in row)]

    if not data:
        return []

    meta = ElementMetadata(
        filename=filename,
        filetype="text/csv" if delimiter == "," else "text/tab-separated-values",
        detection_origin="csv_reader",
    )

    elements = [Table(data=data, metadata=meta)]
    logger.info("Parsed CSV: %d rows, %d columns", len(data), len(data[0]) if data else 0)
    return elements


def parse_tsv(file_path: str) -> List[Element]:
    """Parse TSV file as a single table element."""
    return parse_csv(file_path, delimiter="\t")


# ── JSON ──────────────────────────────────────────────────────────

def parse_json(file_path: str) -> List[Element]:
    """Parse JSON file. Objects → key-value text. Arrays of objects → table."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info("Parsing JSON: %s", file_path)
    filename = os.path.basename(file_path)

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    meta = ElementMetadata(
        filename=filename,
        filetype="application/json",
        detection_origin="json_parser",
    )

    elements: List[Element] = []

    if isinstance(data, list) and data and isinstance(data[0], dict):
        # Array of objects → table
        headers = list(data[0].keys())
        table_data = [headers]
        for item in data:
            row = [str(item.get(h, "")) for h in headers]
            table_data.append(row)
        elements.append(Table(data=table_data, metadata=meta))

    elif isinstance(data, dict):
        # Object → text
        text = json.dumps(data, indent=2, ensure_ascii=False)
        elements.append(NarrativeText(text=text, metadata=meta))

    else:
        text = json.dumps(data, indent=2, ensure_ascii=False)
        elements.append(NarrativeText(text=text, metadata=meta))

    logger.info("Parsed %d elements from JSON", len(elements))
    return elements


# ── TXT ───────────────────────────────────────────────────────────

def parse_txt(file_path: str) -> List[Element]:
    """Parse plain text file. Splits on double newlines into paragraphs."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info("Parsing TXT: %s", file_path)
    filename = os.path.basename(file_path)

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    meta = ElementMetadata(
        filename=filename,
        filetype="text/plain",
        detection_origin="text_parser",
    )

    elements: List[Element] = []
    paragraphs = text.split("\n\n")

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        elements.append(NarrativeText(text=para, metadata=meta))

    logger.info("Parsed %d paragraphs from TXT", len(elements))
    return elements


# ── Markdown ──────────────────────────────────────────────────────

def parse_markdown(file_path: str) -> List[Element]:
    """Parse Markdown file. Detects headings, code blocks, lists, paragraphs."""
    import re

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info("Parsing Markdown: %s", file_path)
    filename = os.path.basename(file_path)

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    meta = ElementMetadata(
        filename=filename,
        filetype="text/markdown",
        detection_origin="markdown_parser",
    )

    elements: List[Element] = []
    lines = text.split("\n")
    i = 0

    while i < len(lines):
        line = lines[i]

        # Heading
        heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)
        if heading_match:
            level = len(heading_match.group(1))
            m = ElementMetadata(**vars(meta))
            m.extra = {**meta.extra, "level": level}
            elements.append(Title(text=heading_match.group(2).strip(), metadata=m))
            i += 1
            continue

        # Code block
        if line.strip().startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            if code_lines:
                elements.append(CodeSnippet(text="\n".join(code_lines), metadata=meta))
            continue

        # Non-empty line → paragraph
        if line.strip():
            para_lines = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith("#") and not lines[i].startswith("```"):
                para_lines.append(lines[i])
                i += 1
            text = " ".join(l.strip() for l in para_lines)
            elements.append(NarrativeText(text=text, metadata=meta))
            continue

        i += 1

    logger.info("Parsed %d elements from Markdown", len(elements))
    return elements
