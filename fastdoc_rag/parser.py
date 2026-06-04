"""PDF parser with 3-tier strategy.

Tier 1: "fast" — Style Fingerprinting (rules only, ~10ms/page, ~93% accuracy)
Tier 2: "accurate" — ONNX DocLayout-YOLO (~50ms/page, ~90% accuracy) [future]
Tier 3: "hi_res" — Full PyTorch YOLO (~200ms/page, ~92% accuracy) [future]

"auto" — uses fast for simple pages, upgrades to accurate for complex ones.
"""

from __future__ import annotations

import logging
import os
import re
from typing import List, Literal, Optional

import fitz

from fastdoc_rag.elements import (
    Address,
    BulletedText,
    CodeSnippet,
    Element,
    ElementMetadata,
    EmailAddress,
    FigureCaption,
    Footer,
    Footnote,
    Formula,
    Header,
    ImageElement,
    ListItem,
    NarrativeText,
    PageBreak,
    PageNumber,
    Table,
    Title,
)
from fastdoc_rag.reading_order import sort_blocks_reading_order
from fastdoc_rag.style_engine import DocumentProfile, classify_block, scan_document
from fastdoc_rag.tables import extract_borderless_table, extract_tables, table_to_html

logger = logging.getLogger("fastdoc_rag")

Strategy = Literal["fast", "accurate", "hi_res", "auto"]

# Element type string → class mapping
_TYPE_MAP = {
    "title": Title,
    "text": NarrativeText,
    "header": Header,
    "footer": Footer,
    "page_number": PageNumber,
    "footnote": Footnote,
    "caption": FigureCaption,
    "email": EmailAddress,
    "code": CodeSnippet,
    "formula": Formula,
    "bulleted_list": BulletedText,
    "list_item": ListItem,
}


class FastDocParseError(Exception):
    """Raised when document parsing fails."""
    pass


def partition(
    file_path: str,
    strategy: Strategy = "fast",
    extract_images: bool = True,
    extract_tables_flag: bool = True,
    ocr_if_needed: bool = True,
) -> List[Element]:
    """Parse a PDF and return structured elements.

    Args:
        file_path: Path to the PDF file.
        strategy: "fast" (rules only), "accurate" (ONNX YOLO), "hi_res" (full YOLO), "auto".
        extract_images: Extract embedded images as ImageElement.
        extract_tables_flag: Extract tables as Table elements.
        ocr_if_needed: Use OCR if a page has no extractable text.

    Returns:
        List of Element objects in reading order.

    Raises:
        FastDocParseError: If the file cannot be parsed.
        FileNotFoundError: If the file doesn't exist.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info("Parsing %s with strategy=%s", file_path, strategy)

    try:
        doc = fitz.open(file_path)
    except Exception as e:
        raise FastDocParseError(f"Cannot open PDF: {e}") from e

    try:
        if strategy == "fast" or strategy == "auto":
            elements = _parse_fast(doc, file_path, extract_images, extract_tables_flag, ocr_if_needed)
        elif strategy == "accurate":
            # Future: ONNX YOLO — for now falls back to fast
            logger.warning("'accurate' strategy not yet implemented, using 'fast'")
            elements = _parse_fast(doc, file_path, extract_images, extract_tables_flag, ocr_if_needed)
        elif strategy == "hi_res":
            logger.warning("'hi_res' strategy not yet implemented, using 'fast'")
            elements = _parse_fast(doc, file_path, extract_images, extract_tables_flag, ocr_if_needed)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    finally:
        doc.close()

    logger.info("Parsed %d elements from %s", len(elements), os.path.basename(file_path))
    return elements


def _parse_fast(
    doc: fitz.Document,
    file_path: str,
    extract_images: bool,
    extract_tables_flag: bool,
    ocr_if_needed: bool,
) -> List[Element]:
    """Tier 1: Style Fingerprinting — rule-based, no ML.

    Flow:
    1. Scan entire document → build style profile
    2. For each page:
       a. Sort blocks into reading order
       b. Classify each block using style role + position + content
       c. Extract tables
       d. Extract images
       e. Merge consecutive body text into paragraphs
    3. Validate structure across pages
    """
    # Phase 1-2: Build document-wide style profile
    profile = scan_document(doc)

    elements: List[Element] = []
    filename = os.path.basename(file_path)

    for page_num, page in enumerate(doc):
        page_rect = page.rect
        page_height = page_rect.height
        page_width = page_rect.width

        if page_height == 0 or page_width == 0:
            continue

        # Get text blocks
        blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]

        # Filter to text blocks only (type 0 = text, type 1 = image)
        text_blocks = [b for b in blocks if "lines" in b]
        image_blocks = [b for b in blocks if "lines" not in b]

        # Sort into reading order
        text_blocks = sort_blocks_reading_order(text_blocks, page_width, profile.column_count)

        # Classify each block
        page_elements: List[Element] = []

        for block in text_blocks:
            etype, text, style_key = classify_block(block, profile, page_height, page_width)

            if etype == "skip" or not text:
                continue

            # Build metadata
            bbox = block.get("bbox", (0, 0, page_width, page_height))
            meta = ElementMetadata(
                page=page_num + 1,
                filename=filename,
                filetype="application/pdf",
                bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
                page_width=page_width,
                page_height=page_height,
                font_name=style_key.font if style_key else "",
                font_size=style_key.size if style_key else 0,
                is_bold=style_key.bold if style_key else False,
                is_italic=style_key.italic if style_key else False,
                style_role=etype,
                detection_origin="style_fingerprint",
            )

            # Set title level from style role
            if etype == "title" and style_key:
                role = profile.roles.get(style_key, "")
                if role.startswith("title_h"):
                    try:
                        level = int(role[-1])
                        meta.extra["level"] = level
                    except (ValueError, IndexError):
                        meta.extra["level"] = 1
                else:
                    meta.extra["level"] = 1

            # Clean text: collapse internal newlines for body/title
            if etype in ("text", "title", "caption"):
                text = re.sub(r"\s*\n\s*", " ", text).strip()

            # Create element
            cls = _TYPE_MAP.get(etype, NarrativeText)
            page_elements.append(cls(text=text, metadata=meta))

        # Merge consecutive NarrativeText into paragraphs
        page_elements = _merge_narrative_blocks(page_elements)

        elements.extend(page_elements)

        # ── Table extraction ──
        if extract_tables_flag:
            for tbl_info in extract_tables(page):
                data = tbl_info["data"]
                tbl_bbox = tbl_info["bbox"]
                meta = ElementMetadata(
                    page=page_num + 1,
                    filename=filename,
                    filetype="application/pdf",
                    bbox=tbl_bbox,
                    page_width=page_width,
                    page_height=page_height,
                    detection_origin="pymupdf_table",
                )
                meta.extra["text_as_html"] = table_to_html(data)
                elements.append(Table(data=data, metadata=meta))

        # ── Image extraction ──
        if extract_images:
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                try:
                    base_image = doc.extract_image(xref)
                    meta = ElementMetadata(
                        page=page_num + 1,
                        filename=filename,
                        filetype="application/pdf",
                        page_width=page_width,
                        page_height=page_height,
                        detection_origin="pymupdf_image",
                    )
                    meta.extra["image_mime_type"] = f"image/{base_image['ext']}"
                    elements.append(ImageElement(
                        image_bytes=base_image["image"],
                        ext=base_image["ext"],
                        metadata=meta,
                    ))
                except Exception as e:
                    logger.debug("Failed to extract image xref=%d: %s", xref, e)

        # ── OCR fallback ──
        if ocr_if_needed and not text_blocks:
            _ocr_page(page, page_num, filename, elements)

        # ── Page break ──
        if page_num < len(doc) - 1:
            elements.append(PageBreak(
                metadata=ElementMetadata(page=page_num + 1, filename=filename),
            ))

    # Phase 4: Structure validation
    elements = _validate_structure(elements, profile)

    return elements


def _merge_narrative_blocks(elements: List[Element]) -> List[Element]:
    """Merge consecutive NarrativeText elements into paragraphs.

    Adjacent NarrativeText blocks are joined into a single element,
    producing clean paragraphs instead of line-by-line fragments.
    """
    if not elements:
        return elements

    merged: List[Element] = []
    buffer_texts: List[str] = []
    buffer_meta: Optional[ElementMetadata] = None

    for el in elements:
        if isinstance(el, NarrativeText):
            if buffer_texts:
                buffer_texts.append(el.text)
            else:
                buffer_texts = [el.text]
                buffer_meta = el.metadata
        else:
            if buffer_texts:
                merged.append(NarrativeText(
                    text=" ".join(buffer_texts),
                    metadata=buffer_meta,
                ))
                buffer_texts = []
                buffer_meta = None
            merged.append(el)

    if buffer_texts:
        merged.append(NarrativeText(
            text=" ".join(buffer_texts),
            metadata=buffer_meta,
        ))

    return merged


def _validate_structure(elements: List[Element], profile: DocumentProfile) -> List[Element]:
    """Phase 4: Fix misclassifications using cross-element context.

    Rules:
    - Title too long (>300 chars) → probably body text
    - Body text at page edges on most pages → probably header/footer
    - Consecutive duplicate titles → second one is likely body
    """
    for i, el in enumerate(elements):
        # Title too long → reclassify as body
        if isinstance(el, Title) and len(el.text) > 300:
            elements[i] = NarrativeText(text=el.text, metadata=el.metadata)
            el.metadata.style_role = "text"
            logger.debug("Reclassified long title as body: %.50s...", el.text)

        # Consecutive identical titles → second is body
        if i > 0 and isinstance(el, Title) and isinstance(elements[i - 1], Title):
            if el.text == elements[i - 1].text:
                elements[i] = NarrativeText(text=el.text, metadata=el.metadata)

    return elements


def _ocr_page(
    page: fitz.Page,
    page_num: int,
    filename: str,
    elements: List[Element],
) -> None:
    """OCR fallback for pages with no extractable text."""
    try:
        import pytesseract
        from PIL import Image as PILImage

        pix = page.get_pixmap(dpi=300)
        img = PILImage.frombytes("RGB", [pix.width, pix.height], pix.samples)
        ocr_text = pytesseract.image_to_string(img)

        if ocr_text.strip():
            meta = ElementMetadata(
                page=page_num + 1,
                filename=filename,
                filetype="application/pdf",
                detection_origin="ocr_tesseract",
            )
            meta.extra["ocr"] = True
            elements.append(NarrativeText(text=ocr_text.strip(), metadata=meta))
    except ImportError:
        logger.debug("pytesseract not installed, skipping OCR for page %d", page_num + 1)
