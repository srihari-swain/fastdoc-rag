"""DOCX parser — Microsoft Word documents.

Uses python-docx to extract paragraphs, tables, images, and lists.
Maps Word styles (Heading 1, Normal, etc.) to element types.
"""

from __future__ import annotations

import io
import logging
import os
from typing import List

from fastdoc_rag.elements import (
    BulletedText,
    CodeSnippet,
    Element,
    ElementMetadata,
    FigureCaption,
    ImageElement,
    ListItem,
    NarrativeText,
    Table,
    Title,
)

logger = logging.getLogger("fastdoc_rag")


def parse_docx(file_path: str) -> List[Element]:
    """Parse a DOCX file and return structured elements.

    Requires: pip install python-docx
    """
    try:
        from docx import Document
        from docx.opc.constants import RELATIONSHIP_TYPE as RT
    except ImportError:
        raise ImportError("python-docx required for DOCX parsing. Install: pip install python-docx")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info("Parsing DOCX: %s", file_path)
    doc = Document(file_path)
    filename = os.path.basename(file_path)
    elements: List[Element] = []

    def make_meta(**extra) -> ElementMetadata:
        meta = ElementMetadata(
            filename=filename,
            filetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            detection_origin="python_docx",
        )
        meta.extra.update(extra)
        return meta

    # Extract paragraphs
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue

        style_name = (para.style.name or "").lower()

        # Map Word styles → element types
        if "heading" in style_name or "title" in style_name:
            # Extract heading level: "Heading 1" → 1, "Heading 2" → 2
            level = 1
            for ch in style_name:
                if ch.isdigit():
                    level = int(ch)
                    break
            meta = make_meta(level=level)
            elements.append(Title(text=text, metadata=meta))

        elif "list" in style_name or "bullet" in style_name:
            elements.append(BulletedText(text=text, metadata=make_meta()))

        elif "caption" in style_name:
            elements.append(FigureCaption(text=text, metadata=make_meta()))

        elif "code" in style_name:
            elements.append(CodeSnippet(text=text, metadata=make_meta()))

        else:
            # Check for bold short text (likely a title without style)
            is_bold = all(
                run.bold for run in para.runs if run.text.strip()
            ) if para.runs else False

            if is_bold and len(text) < 200:
                elements.append(Title(text=text, metadata=make_meta(level=2)))
            else:
                elements.append(NarrativeText(text=text, metadata=make_meta()))

    # Extract tables
    for table in doc.tables:
        data = []
        for row in table.rows:
            row_data = [cell.text.strip() for cell in row.cells]
            data.append(row_data)

        if data:
            meta = make_meta()
            meta.extra["text_as_html"] = _table_data_to_html(data)
            elements.append(Table(data=data, metadata=meta))

    # Extract images
    for rel in doc.part.rels.values():
        if "image" in rel.reltype:
            try:
                image_part = rel.target_part
                image_bytes = image_part.blob
                ext = image_part.content_type.split("/")[-1]
                if ext == "jpeg":
                    ext = "jpg"
                meta = make_meta(image_mime_type=image_part.content_type)
                elements.append(ImageElement(
                    image_bytes=image_bytes, ext=ext, metadata=meta,
                ))
            except Exception as e:
                logger.debug("Failed to extract DOCX image: %s", e)

    logger.info("Parsed %d elements from DOCX", len(elements))
    return elements


def _table_data_to_html(data: List[List[str]]) -> str:
    html = "<table>\n"
    for i, row in enumerate(data):
        tag = "th" if i == 0 else "td"
        html += "  <tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in row) + "</tr>\n"
    html += "</table>"
    return html
