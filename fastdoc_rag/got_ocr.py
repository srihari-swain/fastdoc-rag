"""GOT-OCR 2.0 engine for hi_res strategy.

Replaces MinerU's 7 models with a single 580M model that handles:
- Layout understanding
- OCR (text reading)
- Table structure → Markdown
- Formula → LaTeX
- Chart understanding
- Multi-page processing

Flow (following RAG-Anything's architecture):
1. Render PDF page as image
2. GOT-OCR → Markdown output
3. Parse Markdown → content_list (text, table, equation, image)
4. content_list → Element objects

The content_list format matches RAG-Anything's structure so the
downstream multimodal processing pipeline works identically.
"""

from __future__ import annotations

import io
import logging
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import fitz

from fastdoc_rag.elements import (
    CodeSnippet,
    Element,
    ElementMetadata,
    FigureCaption,
    Formula,
    ImageElement,
    NarrativeText,
    PageBreak,
    Table,
    Title,
)

logger = logging.getLogger("fastdoc_rag")


# ── Singleton Model Loader ────────────────────────────────────────

class _GOTModelSingleton:
    """Lazy singleton for GOT-OCR-2.0 model. Loads once, reuses."""

    _instance = None
    _lock = threading.Lock()
    _model = None
    _processor = None

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
        return cls._instance

    def get_model_and_processor(self, device: str = "cpu"):
        """Load model + processor on first call, return cached on subsequent calls."""
        if self._model is not None:
            return self._model, self._processor

        with self._lock:
            if self._model is not None:
                return self._model, self._processor

            logger.info("Loading GOT-OCR-2.0 model (580M params)...")

            try:
                import torch
                from transformers import AutoModelForImageTextToText, AutoProcessor
            except ImportError:
                raise ImportError(
                    "GOT-OCR-2.0 requires transformers and torch. "
                    "Install with: pip install fastdoc-rag[vlm]"
                )

            model_name = "stepfun-ai/GOT-OCR-2.0-hf"

            self._processor = AutoProcessor.from_pretrained(model_name)

            dtype = torch.float32 if device == "cpu" else torch.bfloat16
            self._model = AutoModelForImageTextToText.from_pretrained(
                model_name,
                dtype=dtype,
            )

            if device != "cpu":
                self._model = self._model.to(device)

            self._model.eval()
            logger.info("GOT-OCR-2.0 loaded on %s", device)
            return self._model, self._processor


_model_singleton = _GOTModelSingleton()


# ── Public API ────────────────────────────────────────────────────

def parse_with_got(
    file_path: str,
    device: str = "cpu",
    extract_images: bool = True,
    render_dpi: int = 150,
) -> Tuple[List[Element], List[Dict[str, Any]]]:
    """Parse PDF using GOT-OCR-2.0 (hi_res strategy).

    Returns:
        elements: List[Element] for downstream chunking/embedding
        content_list: List[Dict] in RAG-Anything format for multimodal processing

    The content_list follows RAG-Anything's structure:
        [
            {"type": "text", "text": "...", "text_level": 0, "page_idx": 0},
            {"type": "table", "table_body": "| | |", "page_idx": 1},
            {"type": "equation", "text": "E=mc^2", "text_format": "latex", "page_idx": 2},
            {"type": "image", "img_path": "...", "page_idx": 3},
        ]
    """
    import torch
    from PIL import Image as PILImage

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    model, processor = _model_singleton.get_model_and_processor(device)
    doc = fitz.open(file_path)
    filename = os.path.basename(file_path)

    elements: List[Element] = []
    content_list: List[Dict[str, Any]] = []

    logger.info("Parsing %d pages with GOT-OCR-2.0", len(doc))

    for page_num, page in enumerate(doc):
        page_rect = page.rect
        page_height = page_rect.height
        page_width = page_rect.width

        # Render page as image
        pix = page.get_pixmap(dpi=render_dpi)
        img = PILImage.frombytes("RGB", [pix.width, pix.height], pix.samples)

        # Run GOT-OCR with formatted output (preserves structure)
        markdown_text = _run_got_ocr(model, processor, img, device)

        logger.debug("Page %d: GOT-OCR returned %d chars", page_num + 1, len(markdown_text))

        # Parse markdown into content_list items + elements
        page_items, page_elements = _parse_markdown_to_content(
            markdown_text, page_num, filename, page_width, page_height,
        )

        content_list.extend(page_items)
        elements.extend(page_elements)

        # Extract embedded images from PDF (GOT-OCR reads text, PyMuPDF extracts images)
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
                        detection_origin="got_ocr+pymupdf",
                    )
                    img_el = ImageElement(
                        image_bytes=base_image["image"],
                        ext=base_image["ext"],
                        metadata=meta,
                    )
                    elements.append(img_el)

                    # Also add to content_list (RAG-Anything format)
                    content_list.append({
                        "type": "image",
                        "img_path": "",  # in-memory, no file path
                        "image_bytes": base_image["image"],
                        "page_idx": page_num,
                    })
                except Exception as e:
                    logger.debug("Failed to extract image xref=%d: %s", xref, e)

        # Page break
        if page_num < len(doc) - 1:
            elements.append(PageBreak(
                metadata=ElementMetadata(page=page_num + 1, filename=filename),
            ))

    doc.close()

    logger.info(
        "GOT-OCR parsed %d elements, %d content_list items from %s",
        len(elements), len(content_list), filename,
    )

    return elements, content_list


# ── GOT-OCR Inference ─────────────────────────────────────────────

def _run_got_ocr(model, processor, image, device: str) -> str:
    """Run GOT-OCR-2.0 on a single page image. Returns text string."""
    import torch

    inputs = processor(image, return_tensors="pt")

    if device != "cpu":
        inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=4096,
            tokenizer=processor.tokenizer,
            stop_strings="<|im_end|>",
        )

    result = processor.batch_decode(generated_ids, skip_special_tokens=True)
    raw = result[0] if result else ""

    # Clean GOT-OCR output: remove system/user/assistant prompt artifacts
    # GOT-OCR returns: "system\n...user\n OCR: assistant\n<actual content>"
    if "assistant" in raw:
        raw = raw.split("assistant", 1)[-1].strip()

    return raw


# ── Markdown → Content List + Elements ────────────────────────────

# Patterns for parsing GOT-OCR markdown output
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)
_TABLE_ROW_RE = re.compile(r"^\|(.+)\|$")
_TABLE_SEP_RE = re.compile(r"^\|[\s\-:|]+\|$")
_INLINE_MATH_RE = re.compile(r"\$([^$]+)\$")
_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```(\w*)\n(.*?)```", re.DOTALL)
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def _parse_markdown_to_content(
    markdown: str,
    page_num: int,
    filename: str,
    page_width: float,
    page_height: float,
) -> Tuple[List[Dict], List[Element]]:
    """Parse GOT-OCR markdown output into content_list + elements.

    Maps markdown structures to RAG-Anything content_list format AND
    FastDoc-RAG Element objects simultaneously.
    """
    content_list: List[Dict] = []
    elements: List[Element] = []

    def make_meta(**extra) -> ElementMetadata:
        meta = ElementMetadata(
            page=page_num + 1,
            filename=filename,
            filetype="application/pdf",
            page_width=page_width,
            page_height=page_height,
            detection_origin="got_ocr",
        )
        meta.extra.update(extra)
        return meta

    if not markdown.strip():
        return content_list, elements

    # Step 1: Extract code blocks first (before other parsing)
    code_blocks: List[Tuple[int, int, str, str]] = []
    for m in _CODE_BLOCK_RE.finditer(markdown):
        code_blocks.append((m.start(), m.end(), m.group(1), m.group(2)))

    # Step 2: Extract display math blocks
    math_blocks: List[Tuple[int, int, str]] = []
    for m in _DISPLAY_MATH_RE.finditer(markdown):
        # Don't extract if inside a code block
        if not any(cb[0] <= m.start() < cb[1] for cb in code_blocks):
            math_blocks.append((m.start(), m.end(), m.group(1).strip()))

    # Step 3: Process line by line, skipping regions already handled
    lines = markdown.split("\n")
    i = 0
    text_buffer: List[str] = []

    def flush_text():
        nonlocal text_buffer
        if text_buffer:
            text = "\n".join(text_buffer).strip()
            if text:
                # Check for inline math
                if _INLINE_MATH_RE.search(text):
                    # Extract inline math as separate formula elements
                    for m in _INLINE_MATH_RE.finditer(text):
                        content_list.append({
                            "type": "equation",
                            "text": m.group(1),
                            "text_format": "latex",
                            "page_idx": page_num,
                        })
                        elements.append(Formula(text=m.group(1), metadata=make_meta()))

                    # Clean text (remove inline math markers)
                    clean_text = _INLINE_MATH_RE.sub(r"\1", text)
                    if clean_text.strip():
                        content_list.append({
                            "type": "text",
                            "text": clean_text,
                            "text_level": 0,
                            "page_idx": page_num,
                        })
                        elements.append(NarrativeText(text=clean_text, metadata=make_meta()))
                else:
                    content_list.append({
                        "type": "text",
                        "text": text,
                        "text_level": 0,
                        "page_idx": page_num,
                    })
                    elements.append(NarrativeText(text=text, metadata=make_meta()))
            text_buffer = []

    while i < len(lines):
        line = lines[i]

        # ── Heading ──
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            flush_text()
            level = len(heading_match.group(1))
            title_text = heading_match.group(2).strip()

            content_list.append({
                "type": "text",
                "text": title_text,
                "text_level": level,
                "page_idx": page_num,
            })
            meta = make_meta(level=level)
            elements.append(Title(text=title_text, metadata=meta))
            i += 1
            continue

        # ── Display math ($$...$$) ──
        if line.strip().startswith("$$"):
            flush_text()
            math_text = line.strip().strip("$").strip()

            # Multi-line display math
            if not math_text or line.strip() == "$$":
                math_lines = []
                i += 1
                while i < len(lines) and not lines[i].strip().startswith("$$"):
                    math_lines.append(lines[i])
                    i += 1
                math_text = "\n".join(math_lines).strip()
                i += 1  # skip closing $$
            else:
                i += 1

            if math_text:
                content_list.append({
                    "type": "equation",
                    "text": math_text,
                    "text_format": "latex",
                    "page_idx": page_num,
                })
                elements.append(Formula(text=math_text, metadata=make_meta()))
            continue

        # ── Code block ──
        if line.strip().startswith("```"):
            flush_text()
            lang = line.strip().lstrip("`").strip()
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```

            code_text = "\n".join(code_lines)
            if code_text.strip():
                content_list.append({
                    "type": "text",
                    "text": code_text,
                    "text_level": 0,
                    "page_idx": page_num,
                })
                elements.append(CodeSnippet(text=code_text, metadata=make_meta()))
            continue

        # ── Table ──
        if _TABLE_ROW_RE.match(line.strip()):
            flush_text()
            table_lines = []

            while i < len(lines) and (_TABLE_ROW_RE.match(lines[i].strip()) or _TABLE_SEP_RE.match(lines[i].strip())):
                if not _TABLE_SEP_RE.match(lines[i].strip()):
                    table_lines.append(lines[i].strip())
                i += 1

            if table_lines:
                data = _parse_markdown_table(table_lines)
                if data and len(data) > 0:
                    table_body = "\n".join(table_lines)
                    content_list.append({
                        "type": "table",
                        "table_body": table_body,
                        "table_caption": [],
                        "table_footnote": [],
                        "page_idx": page_num,
                    })
                    elements.append(Table(data=data, metadata=make_meta()))
            continue

        # ── Image reference ──
        img_match = _IMAGE_RE.match(line.strip())
        if img_match:
            flush_text()
            caption = img_match.group(1)
            if caption:
                content_list.append({
                    "type": "text",
                    "text": caption,
                    "text_level": 0,
                    "page_idx": page_num,
                })
                elements.append(FigureCaption(text=caption, metadata=make_meta()))
            i += 1
            continue

        # ── Empty line ──
        if not line.strip():
            flush_text()
            i += 1
            continue

        # ── Regular text ──
        text_buffer.append(line)
        i += 1

    flush_text()
    return content_list, elements


def _parse_markdown_table(lines: List[str]) -> List[List[str]]:
    """Parse markdown table rows into list-of-lists."""
    data = []
    for line in lines:
        cells = [c.strip() for c in line.strip("|").split("|")]
        data.append(cells)
    return data
