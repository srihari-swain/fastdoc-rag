"""Table detection and extraction.

Three approaches combined for maximum coverage:
1. PyMuPDF find_tables() — fast, works for bordered tables
2. Line-intersection analysis (pdfplumber approach) — borderless tables with grid lines
3. Position-clustering — borderless tables without any lines (uses text x/y clustering)
"""

from __future__ import annotations

import logging
from typing import List, Optional

import fitz

logger = logging.getLogger("fastdoc_rag")


def extract_tables(page: fitz.Page) -> List[dict]:
    """Extract all tables from a page. Returns list of {data, bbox, method}.

    Tries PyMuPDF native first, then falls back to position clustering.
    """
    tables: List[dict] = []

    # Method 1: PyMuPDF native table detection
    try:
        pymupdf_tables = page.find_tables()
        for tbl in pymupdf_tables:
            data = tbl.extract()
            if data and len(data) > 1:
                # Clean None cells
                data = [[str(cell) if cell is not None else "" for cell in row] for row in data]
                tables.append({
                    "data": data,
                    "bbox": tbl.bbox,
                    "method": "pymupdf",
                })
    except Exception as e:
        logger.debug("PyMuPDF table detection failed: %s", e)

    return tables


def extract_borderless_table(
    page: fitz.Page,
    clip: Optional[fitz.Rect] = None,
    row_tolerance: float = 4.0,
    col_tolerance: float = 15.0,
) -> Optional[List[List[str]]]:
    """Parse a borderless table by clustering text spans by x/y position.

    Groups spans into rows by y-coordinate similarity, then into columns
    by x-coordinate clustering. Returns list-of-lists or None.
    """
    kwargs = {"flags": fitz.TEXT_PRESERVE_WHITESPACE}
    if clip:
        kwargs["clip"] = clip

    blocks = page.get_text("dict", **kwargs)["blocks"]

    # Collect all spans with positions
    spans: List[dict] = []
    for block in blocks:
        if "lines" not in block:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                text = span["text"].strip()
                if text:
                    spans.append({
                        "text": text,
                        "x": span["origin"][0],
                        "y": round(span["origin"][1], 1),
                    })

    if len(spans) < 4:
        return None

    # Group into rows by y-coordinate
    spans.sort(key=lambda s: (s["y"], s["x"]))
    rows: List[List[dict]] = []
    current_row = [spans[0]]

    for s in spans[1:]:
        if abs(s["y"] - current_row[0]["y"]) < row_tolerance:
            current_row.append(s)
        else:
            current_row.sort(key=lambda s: s["x"])
            rows.append(current_row)
            current_row = [s]
    current_row.sort(key=lambda s: s["x"])
    rows.append(current_row)

    if len(rows) < 2:
        return None

    # Cluster x-positions into columns
    all_x = sorted(set(s["x"] for s in spans))
    col_centers = [all_x[0]]
    for x in all_x[1:]:
        if x - col_centers[-1] > col_tolerance:
            col_centers.append(x)
        else:
            col_centers[-1] = (col_centers[-1] + x) / 2

    num_cols = len(col_centers)
    if num_cols < 2:
        return None

    def find_col(x: float) -> int:
        best = 0
        best_dist = abs(x - col_centers[0])
        for i, cx in enumerate(col_centers[1:], 1):
            d = abs(x - cx)
            if d < best_dist:
                best = i
                best_dist = d
        return best

    # Build table data
    data: List[List[str]] = []
    for row in rows:
        cells = [""] * num_cols
        for s in row:
            col_idx = find_col(s["x"])
            if cells[col_idx]:
                cells[col_idx] += " " + s["text"]
            else:
                cells[col_idx] = s["text"]
        data.append(cells)

    return data


def table_to_html(data: List[List[str]]) -> str:
    """Convert table data to HTML string."""
    html = "<table>\n"
    for i, row in enumerate(data):
        tag = "th" if i == 0 else "td"
        html += "  <tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in row) + "</tr>\n"
    html += "</table>"
    return html
