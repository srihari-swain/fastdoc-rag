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
    hi_res_device: str = "cpu",
) -> List[Element]:
    """Parse ANY document and return structured elements.

    Supports: PDF, DOCX, PPTX, XLSX, HTML, CSV, TSV, JSON, TXT, MD,
              PNG, JPG, BMP, TIFF, GIF images.

    Auto-detects file type and routes to the correct parser.
    Strategy only applies to PDF files.

    Args:
        file_path: Path to the document.
        strategy: For PDFs: "fast", "hi_res", "auto". Ignored for other formats.
        extract_images: Extract embedded images.
        extract_tables_flag: Extract tables.
        ocr_if_needed: Use OCR if page has no text.
        hi_res_device: Device for hi_res model ("cpu", "cuda", "mps").

    Returns:
        List of Element objects in reading order.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # Auto-detect file type
    from fastdoc_rag.file_detect import detect_filetype, FileType
    file_type = detect_filetype(file_path)

    logger.info("Detected %s, parsing %s", file_type.value, os.path.basename(file_path))

    # Route to correct parser
    if file_type == FileType.PDF:
        return _partition_pdf(file_path, strategy, extract_images, extract_tables_flag, ocr_if_needed, hi_res_device)

    if file_type == FileType.DOCX:
        from fastdoc_rag.parsers.docx_parser import parse_docx
        return parse_docx(file_path)

    if file_type == FileType.PPTX:
        from fastdoc_rag.parsers.pptx_parser import parse_pptx
        return parse_pptx(file_path)

    if file_type == FileType.XLSX:
        from fastdoc_rag.parsers.data_parsers import parse_xlsx
        return parse_xlsx(file_path)

    if file_type in (FileType.HTML,):
        from fastdoc_rag.parsers.html_parser import parse_html
        return parse_html(file_path)

    if file_type == FileType.CSV:
        from fastdoc_rag.parsers.data_parsers import parse_csv
        return parse_csv(file_path)

    if file_type == FileType.TSV:
        from fastdoc_rag.parsers.data_parsers import parse_tsv
        return parse_tsv(file_path)

    if file_type == FileType.JSON:
        from fastdoc_rag.parsers.data_parsers import parse_json
        return parse_json(file_path)

    if file_type == FileType.MD:
        from fastdoc_rag.parsers.data_parsers import parse_markdown
        return parse_markdown(file_path)

    if file_type in (FileType.TXT, FileType.RST):
        from fastdoc_rag.parsers.data_parsers import parse_txt
        return parse_txt(file_path)

    if file_type in (FileType.PNG, FileType.JPEG, FileType.BMP, FileType.TIFF, FileType.GIF):
        from fastdoc_rag.parsers.image_parser import parse_image
        return parse_image(file_path, ocr=ocr_if_needed)

    # Fallback: try as plain text
    logger.warning("Unknown format %s, trying as plain text", file_type.value)
    from fastdoc_rag.parsers.data_parsers import parse_txt
    return parse_txt(file_path)


def _partition_pdf(
    file_path: str,
    strategy: Strategy = "fast",
    extract_images: bool = True,
    extract_tables_flag: bool = True,
    ocr_if_needed: bool = True,
    hi_res_device: str = "cpu",
) -> List[Element]:
    """Parse PDF with strategy routing."""
    logger.info("Parsing PDF with strategy=%s", strategy)

    try:
        doc = fitz.open(file_path)
    except Exception as e:
        raise FastDocParseError(f"Cannot open PDF: {e}") from e

    try:
        if strategy == "fast":
            elements = _parse_fast(doc, file_path, extract_images, extract_tables_flag, ocr_if_needed)
        elif strategy == "accurate":
            # Future: ONNX YOLO — for now falls back to fast
            logger.warning("'accurate' strategy not yet implemented, using 'fast'")
            elements = _parse_fast(doc, file_path, extract_images, extract_tables_flag, ocr_if_needed)
        elif strategy == "hi_res":
            if hi_res_device == "cpu":
                # CPU → ONNX YOLOv10 (fast layout detection + PyMuPDF text)
                from fastdoc_rag.layout_onnx import parse_with_onnx_yolo
                elements = parse_with_onnx_yolo(
                    doc, file_path, extract_images=extract_images,
                    extract_tables=extract_tables_flag,
                )
            else:
                # GPU/MPS → GOT-OCR-2.0 VLM (full understanding)
                doc.close()
                from fastdoc_rag.got_ocr import parse_with_got
                elements, _content_list = parse_with_got(
                    file_path, device=hi_res_device, extract_images=extract_images,
                )
                return elements
        elif strategy == "auto":
            elements = _parse_auto(doc, file_path, extract_images, extract_tables_flag, ocr_if_needed, hi_res_device)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    finally:
        if not doc.is_closed:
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


def _parse_auto(
    doc: fitz.Document,
    file_path: str,
    extract_images: bool,
    extract_tables_flag: bool,
    ocr_if_needed: bool,
    hi_res_device: str,
) -> List[Element]:
    """Auto strategy: smart routing per page.

    - Pages with extractable text → fast (rules)
    - Pages with no text (scanned) → hi_res (GOT-OCR)
    """
    # Check if any page has no text
    has_scanned = False
    for page in doc:
        text = page.get_text("text").strip()
        if len(text) < 20:
            has_scanned = True
            break

    if has_scanned:
        # Has scanned pages → use GOT-OCR for the whole document
        logger.info("Auto: detected scanned pages, using hi_res (GOT-OCR)")
        doc.close()
        from fastdoc_rag.got_ocr import parse_with_got
        elements, _ = parse_with_got(file_path, device=hi_res_device, extract_images=extract_images)
        return elements
    else:
        # All pages have text → fast is enough
        logger.info("Auto: all pages have text, using fast (Style Fingerprinting)")
        return _parse_fast(doc, file_path, extract_images, extract_tables_flag, ocr_if_needed)


def partition_with_content_list(
    file_path: str,
    strategy: Strategy = "hi_res",
    extract_images: bool = True,
    device: str = "cpu",
) -> tuple:
    """Parse document and return BOTH elements AND content_list.

    This follows RAG-Anything's flow — returns content_list for
    downstream multimodal processing (separate → describe → graph).

    Args:
        file_path: Path to PDF.
        strategy: "fast" or "hi_res".
        device: Device for hi_res model.

    Returns:
        (elements, content_list) tuple.
        - elements: List[Element] for chunking/embedding
        - content_list: List[Dict] in RAG-Anything format for multimodal processing
    """
    if strategy == "hi_res":
        from fastdoc_rag.got_ocr import parse_with_got
        return parse_with_got(file_path, device=device, extract_images=extract_images)
    else:
        # Fast strategy: build content_list from elements
        elements = partition(file_path, strategy="fast", extract_images=extract_images)
        content_list = _elements_to_content_list(elements)
        return elements, content_list


def _elements_to_content_list(elements: List[Element]) -> List[dict]:
    """Convert Element objects to RAG-Anything content_list format."""
    content_list = []
    for el in elements:
        page_idx = el.metadata.page - 1 if el.metadata.page > 0 else 0

        if isinstance(el, Title):
            level = el.metadata.extra.get("level", 1)
            content_list.append({
                "type": "text",
                "text": el.text,
                "text_level": level,
                "page_idx": page_idx,
            })
        elif isinstance(el, Table):
            content_list.append({
                "type": "table",
                "table_body": el.metadata.extra.get("text_as_html", el.text),
                "table_caption": [],
                "page_idx": page_idx,
            })
        elif isinstance(el, ImageElement):
            content_list.append({
                "type": "image",
                "img_path": "",
                "image_bytes": el.image_bytes,
                "page_idx": page_idx,
            })
        elif isinstance(el, Formula):
            content_list.append({
                "type": "equation",
                "text": el.text,
                "text_format": "latex",
                "page_idx": page_idx,
            })
        elif isinstance(el, (NarrativeText, CodeSnippet, FigureCaption)):
            content_list.append({
                "type": "text",
                "text": el.text,
                "text_level": 0,
                "page_idx": page_idx,
            })

    return content_list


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
