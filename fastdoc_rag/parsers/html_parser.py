"""HTML parser — web pages and HTML documents.

Uses BeautifulSoup to parse HTML DOM and map tags to element types.
"""

from __future__ import annotations

import logging
import os
import re
from typing import List

from fastdoc_rag.elements import (
    BulletedText,
    CodeSnippet,
    Element,
    ElementMetadata,
    FigureCaption,
    Formula,
    Header,
    Footer,
    ListItem,
    NarrativeText,
    Table,
    Title,
)

logger = logging.getLogger("fastdoc_rag")

# HTML tags → element types
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_LIST_TAGS = {"li"}
_CODE_TAGS = {"code", "pre"}
_TABLE_TAGS = {"table"}
_SKIP_TAGS = {"script", "style", "noscript", "meta", "link", "head"}


def parse_html(file_path: str = "", html_text: str = "") -> List[Element]:
    """Parse HTML file or string and return structured elements.

    Requires: pip install beautifulsoup4 lxml
    """
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError("beautifulsoup4 required for HTML parsing. Install: pip install beautifulsoup4 lxml")

    if file_path:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            html_text = f.read()

    if not html_text:
        return []

    logger.info("Parsing HTML: %s", file_path or "(string)")
    filename = os.path.basename(file_path) if file_path else ""

    soup = BeautifulSoup(html_text, "lxml")

    # Remove script/style tags
    for tag in soup.find_all(_SKIP_TAGS):
        tag.decompose()

    elements: List[Element] = []

    def make_meta(**extra) -> ElementMetadata:
        meta = ElementMetadata(
            filename=filename,
            filetype="text/html",
            detection_origin="beautifulsoup",
        )
        meta.extra.update(extra)
        return meta

    # Extract title from <title> tag
    title_tag = soup.find("title")
    if title_tag and title_tag.string:
        elements.append(Title(text=title_tag.string.strip(), metadata=make_meta(level=1)))

    # Walk through body content
    body = soup.find("body") or soup

    for tag in body.find_all(True, recursive=True):
        tag_name = tag.name.lower()

        # Skip already-processed children
        if tag.parent and tag.parent.name in _SKIP_TAGS:
            continue

        # Headings
        if tag_name in _HEADING_TAGS:
            text = tag.get_text(strip=True)
            if text:
                level = int(tag_name[1])
                elements.append(Title(text=text, metadata=make_meta(level=level)))

        # Paragraphs
        elif tag_name == "p":
            text = tag.get_text(strip=True)
            if text:
                # Check if it's a caption
                cls = tag.get("class", [])
                if any("caption" in c.lower() for c in cls):
                    elements.append(FigureCaption(text=text, metadata=make_meta()))
                else:
                    elements.append(NarrativeText(text=text, metadata=make_meta()))

        # Lists
        elif tag_name == "li":
            text = tag.get_text(strip=True)
            if text:
                parent_tag = tag.parent.name if tag.parent else ""
                if parent_tag == "ul":
                    elements.append(BulletedText(text=text, metadata=make_meta()))
                else:
                    elements.append(ListItem(text=text, metadata=make_meta()))

        # Code blocks
        elif tag_name == "pre":
            text = tag.get_text(strip=False)
            if text.strip():
                elements.append(CodeSnippet(text=text.strip(), metadata=make_meta()))

        # Tables
        elif tag_name == "table":
            data = _parse_html_table(tag)
            if data:
                meta = make_meta()
                meta.extra["text_as_html"] = str(tag)
                elements.append(Table(data=data, metadata=meta))

        # Blockquotes
        elif tag_name == "blockquote":
            text = tag.get_text(strip=True)
            if text:
                elements.append(NarrativeText(text=text, metadata=make_meta()))

    # Deduplicate (BeautifulSoup can find nested elements twice)
    elements = _deduplicate(elements)

    logger.info("Parsed %d elements from HTML", len(elements))
    return elements


def _parse_html_table(table_tag) -> List[List[str]]:
    """Parse HTML <table> tag into list-of-lists."""
    data = []
    for row in table_tag.find_all("tr"):
        cells = []
        for cell in row.find_all(["th", "td"]):
            cells.append(cell.get_text(strip=True))
        if cells:
            data.append(cells)
    return data


def _deduplicate(elements: List[Element]) -> List[Element]:
    """Remove duplicate elements (same text + same type)."""
    seen = set()
    result = []
    for el in elements:
        key = (type(el).__name__, el.text)
        if key not in seen:
            seen.add(key)
            result.append(el)
    return result
