"""PPTX parser — Microsoft PowerPoint presentations.

Extracts slide titles, text boxes, tables, and images.
Each slide becomes a section.
"""

from __future__ import annotations

import logging
import os
from typing import List

from fastdoc_rag.elements import (
    Element,
    ElementMetadata,
    ImageElement,
    NarrativeText,
    Table,
    Title,
)

logger = logging.getLogger("fastdoc_rag")


def parse_pptx(file_path: str) -> List[Element]:
    """Parse a PPTX file and return structured elements.

    Requires: pip install python-pptx
    """
    try:
        from pptx import Presentation
        from pptx.util import Inches
    except ImportError:
        raise ImportError("python-pptx required for PPTX parsing. Install: pip install python-pptx")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info("Parsing PPTX: %s", file_path)
    prs = Presentation(file_path)
    filename = os.path.basename(file_path)
    elements: List[Element] = []

    for slide_num, slide in enumerate(prs.slides, 1):
        def make_meta(**extra) -> ElementMetadata:
            meta = ElementMetadata(
                page=slide_num,
                filename=filename,
                filetype="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                detection_origin="python_pptx",
            )
            meta.extra.update(extra)
            return meta

        # Extract slide title
        if slide.shapes.title:
            title_text = slide.shapes.title.text.strip()
            if title_text:
                elements.append(Title(text=title_text, metadata=make_meta(level=1)))

        # Extract text from all shapes
        for shape in slide.shapes:
            if shape.has_text_frame:
                # Skip if it's the title (already extracted)
                if shape == slide.shapes.title:
                    continue

                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text:
                        elements.append(NarrativeText(text=text, metadata=make_meta()))

            # Tables
            if shape.has_table:
                tbl = shape.table
                data = []
                for row in tbl.rows:
                    row_data = [cell.text.strip() for cell in row.cells]
                    data.append(row_data)
                if data:
                    elements.append(Table(data=data, metadata=make_meta()))

            # Images
            if hasattr(shape, "image"):
                try:
                    image_bytes = shape.image.blob
                    ext = shape.image.content_type.split("/")[-1]
                    if ext == "jpeg":
                        ext = "jpg"
                    meta = make_meta(image_mime_type=shape.image.content_type)
                    elements.append(ImageElement(
                        image_bytes=image_bytes, ext=ext, metadata=meta,
                    ))
                except Exception as e:
                    logger.debug("Failed to extract PPTX image: %s", e)

        # Slide notes
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                meta = make_meta()
                meta.extra["is_notes"] = True
                elements.append(NarrativeText(text=notes, metadata=meta))

    logger.info("Parsed %d elements from PPTX (%d slides)", len(elements), len(prs.slides))
    return elements
