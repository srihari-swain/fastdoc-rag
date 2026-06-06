"""ONNX YOLOv10 layout detection engine for hi_res on CPU.

Uses YOLOv10-medium trained on DocLayNet (11 classes, mAP 0.780).
No PyTorch needed — just onnxruntime (~50MB).

Flow:
  1. Render PDF page as image
  2. ONNX YOLOv10 detects layout regions (title, text, table, figure, etc.)
  3. PyMuPDF extracts text from each detected region
  4. Returns List[Element]

Speed: ~50-80ms/page on CPU (6-10x faster than Unstructured's YOLOX)
"""

from __future__ import annotations

import logging
import os
import threading
from typing import List, Optional, Tuple

import fitz
import numpy as np

from fastdoc_rag.elements import (
    BulletedText,
    CodeSnippet,
    Element,
    ElementMetadata,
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
from fastdoc_rag.tables import extract_borderless_table, extract_tables, table_to_html

logger = logging.getLogger("fastdoc_rag")

# DocLayNet 11 classes detected by YOLOv10
DOCLAYNET_CLASSES = {
    0: "caption",
    1: "footnote",
    2: "formula",
    3: "list_item",
    4: "page_footer",
    5: "page_header",
    6: "picture",
    7: "section_header",
    8: "table",
    9: "text",
    10: "title",
}

# Map DocLayNet classes → FastDoc element types
CLASS_TO_ELEMENT = {
    "caption": FigureCaption,
    "footnote": Footnote,
    "formula": Formula,
    "list_item": ListItem,
    "page_footer": Footer,
    "page_header": Header,
    "picture": None,         # handled separately as ImageElement
    "section_header": Title,
    "table": None,           # handled separately as Table
    "text": NarrativeText,
    "title": Title,
}


# ── Model Singleton ───────────────────────────────────────────────

class _ONNXModelSingleton:
    """Lazy singleton for ONNX YOLOv10 model."""

    _instance = None
    _lock = threading.Lock()
    _session = None

    MODEL_REPO = "Oblix/yolov10m-doclaynet_ONNX_document-layout-analysis"
    MODEL_FILE = "onnx/model.onnx"

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
        return cls._instance

    def get_session(self):
        """Load ONNX model on first call, return cached session."""
        if self._session is not None:
            return self._session

        with self._lock:
            if self._session is not None:
                return self._session

            try:
                import onnxruntime as ort
            except ImportError:
                raise ImportError(
                    "ONNX YOLOv10 requires onnxruntime. "
                    "Install with: pip install fastdoc-rag[ml]"
                )

            model_path = self._get_model_path()

            logger.info("Loading ONNX YOLOv10 model from %s", model_path)
            self._session = ort.InferenceSession(
                model_path,
                providers=["CPUExecutionProvider"],
            )
            logger.info("ONNX YOLOv10 loaded (CPU)")
            return self._session

    def _get_model_path(self) -> str:
        """Download model from HuggingFace if not cached."""
        try:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(
                repo_id=self.MODEL_REPO,
                filename=self.MODEL_FILE,
            )
            return path
        except ImportError:
            raise ImportError(
                "huggingface_hub required to download ONNX model. "
                "Install with: pip install huggingface_hub"
            )


_model_singleton = _ONNXModelSingleton()


# ── Public API ────────────────────────────────────────────────────

def parse_with_onnx_yolo(
    doc: fitz.Document,
    file_path: str,
    extract_images: bool = True,
    extract_tables: bool = True,
    conf_threshold: float = 0.35,
    render_dpi: int = 200,
) -> List[Element]:
    """Parse PDF using ONNX YOLOv10 layout detection + PyMuPDF text.

    Args:
        doc: Open PyMuPDF document.
        file_path: Path to PDF file.
        extract_images: Extract images from detected picture regions.
        extract_tables: Extract tables from detected table regions.
        conf_threshold: Confidence threshold for detections.
        render_dpi: DPI for page rendering.

    Returns:
        List[Element] in reading order.
    """
    from PIL import Image as PILImage

    session = _model_singleton.get_session()
    filename = os.path.basename(file_path)
    elements: List[Element] = []

    # Get model input shape
    input_info = session.get_inputs()[0]
    input_name = input_info.name
    _, _, model_h, model_w = input_info.shape  # e.g., (1, 3, 640, 640)

    logger.info("Parsing %d pages with ONNX YOLOv10 (%dx%d)", len(doc), model_w, model_h)

    for page_num, page in enumerate(doc):
        page_rect = page.rect
        page_height = page_rect.height
        page_width = page_rect.width

        # Render page as image
        pix = page.get_pixmap(dpi=render_dpi)
        img = PILImage.frombytes("RGB", [pix.width, pix.height], pix.samples)
        orig_w, orig_h = img.size

        # Preprocess for YOLO: resize + normalize
        img_resized = img.resize((model_w, model_h))
        img_array = np.array(img_resized, dtype=np.float32) / 255.0
        img_array = img_array.transpose(2, 0, 1)  # HWC → CHW
        img_array = np.expand_dims(img_array, axis=0)  # add batch dim

        # Run inference
        outputs = session.run(None, {input_name: img_array})
        detections = outputs[0][0]  # shape: (N, 6) → [x1, y1, x2, y2, score, class_id]

        # Scale factors (model coords → original image → PDF coords)
        scale_x = orig_w / model_w
        scale_y = orig_h / model_h
        pdf_scale_x = page_width / orig_w
        pdf_scale_y = page_height / orig_h

        # Pre-extract tables from page (for matching with YOLO table regions)
        page_tables = []
        if extract_tables:
            page_tables = extract_tables_fn(page)

        # Process detections
        page_elements: List[Element] = []

        for det in detections:
            x1, y1, x2, y2, score, class_id = det

            if score < conf_threshold:
                continue

            class_id = int(class_id)
            class_name = DOCLAYNET_CLASSES.get(class_id, "text")

            # Scale to original image coords
            ix1 = x1 * scale_x
            iy1 = y1 * scale_y
            ix2 = x2 * scale_x
            iy2 = y2 * scale_y

            # Scale to PDF coords
            pdf_x1 = ix1 * pdf_scale_x
            pdf_y1 = iy1 * pdf_scale_y
            pdf_x2 = ix2 * pdf_scale_x
            pdf_y2 = iy2 * pdf_scale_y

            clip = fitz.Rect(pdf_x1, pdf_y1, pdf_x2, pdf_y2)

            meta = ElementMetadata(
                page=page_num + 1,
                filename=filename,
                filetype="application/pdf",
                bbox=(pdf_x1, pdf_y1, pdf_x2, pdf_y2),
                page_width=page_width,
                page_height=page_height,
                detection_origin="onnx_yolov10",
                detection_confidence=float(score),
            )
            meta.extra["detection_class"] = class_name

            # ── Handle picture regions ──
            if class_name == "picture":
                if extract_images:
                    cropped = img.crop((int(ix1), int(iy1), int(ix2), int(iy2)))
                    import io
                    buf = io.BytesIO()
                    cropped.save(buf, format="PNG")
                    meta.extra["image_mime_type"] = "image/png"
                    page_elements.append(ImageElement(
                        image_bytes=buf.getvalue(), ext="png", metadata=meta,
                    ))
                continue

            # ── Handle table regions ──
            if class_name == "table":
                if extract_tables:
                    table_data = _extract_table_from_region(page, clip, page_tables)
                    if table_data:
                        meta.extra["text_as_html"] = table_to_html(table_data)
                        page_elements.append(Table(data=table_data, metadata=meta))
                    else:
                        # Fallback: extract text from table region
                        text = page.get_text("text", clip=clip).strip()
                        if text:
                            page_elements.append(NarrativeText(text=text, metadata=meta))
                continue

            # ── Handle text regions ──
            text = page.get_text("text", clip=clip).strip()
            if not text:
                continue

            # Clean newlines for single-block text
            import re
            text = re.sub(r"\s*\n\s*", " ", text).strip()

            # Set title level for section headers
            if class_name == "section_header":
                meta.extra["level"] = 2
            elif class_name == "title":
                meta.extra["level"] = 1

            # Create element
            element_cls = CLASS_TO_ELEMENT.get(class_name, NarrativeText)
            if element_cls:
                page_elements.append(element_cls(text=text, metadata=meta))

        # Sort by y-position (top to bottom reading order)
        page_elements.sort(key=lambda el: el.metadata.bbox[1] if el.metadata.bbox else 0)

        elements.extend(page_elements)

        # Page break
        if page_num < len(doc) - 1:
            elements.append(PageBreak(
                metadata=ElementMetadata(page=page_num + 1, filename=filename),
            ))

    logger.info("ONNX YOLOv10 parsed %d elements from %s", len(elements), filename)
    return elements


# ── Helpers ───────────────────────────────────────────────────────

def extract_tables_fn(page: fitz.Page) -> list:
    """Wrapper to avoid name conflict with extract_tables parameter."""
    return extract_tables(page)


def _extract_table_from_region(
    page: fitz.Page,
    clip: fitz.Rect,
    page_tables: list,
) -> Optional[List[List[str]]]:
    """Extract table data from a detected table region.

    Tries:
    1. Match with PyMuPDF pre-extracted tables by bbox overlap
    2. Borderless table parsing (position clustering)
    """
    # Try matching with PyMuPDF tables
    for tbl_info in page_tables:
        tbl_rect = fitz.Rect(tbl_info["bbox"])
        if clip.intersects(tbl_rect):
            return tbl_info["data"]

    # Try borderless table parsing
    data = extract_borderless_table(page, clip=clip)
    if data and len(data) > 1:
        return data

    return None
