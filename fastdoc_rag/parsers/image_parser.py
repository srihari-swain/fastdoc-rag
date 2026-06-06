"""Image parser — OCR on image files (PNG, JPG, TIFF, BMP).

Uses Tesseract OCR to extract text from images.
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
)

logger = logging.getLogger("fastdoc_rag")


def parse_image(file_path: str, ocr: bool = True) -> List[Element]:
    """Parse an image file. Optionally runs OCR for text extraction.

    Requires: pip install Pillow pytesseract
    """
    try:
        from PIL import Image as PILImage
    except ImportError:
        raise ImportError("Pillow required for image parsing. Install: pip install Pillow")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info("Parsing image: %s (ocr=%s)", file_path, ocr)
    filename = os.path.basename(file_path)
    ext = os.path.splitext(file_path)[1].lstrip(".").lower()
    if ext == "jpg":
        ext = "jpeg"

    # Read image bytes
    with open(file_path, "rb") as f:
        image_bytes = f.read()

    meta = ElementMetadata(
        filename=filename,
        filetype=f"image/{ext}",
        detection_origin="image_parser",
    )
    meta.extra["image_mime_type"] = f"image/{ext}"

    elements: List[Element] = [
        ImageElement(image_bytes=image_bytes, ext=ext, metadata=meta)
    ]

    # OCR
    if ocr:
        try:
            import pytesseract
            img = PILImage.open(file_path)
            ocr_text = pytesseract.image_to_string(img).strip()

            if ocr_text:
                ocr_meta = ElementMetadata(
                    filename=filename,
                    filetype=f"image/{ext}",
                    detection_origin="ocr_tesseract",
                )
                ocr_meta.extra["ocr"] = True
                elements.append(NarrativeText(text=ocr_text, metadata=ocr_meta))
                logger.info("OCR extracted %d chars from image", len(ocr_text))

        except ImportError:
            logger.debug("pytesseract not installed, skipping OCR")
        except Exception as e:
            logger.warning("OCR failed on %s: %s", file_path, e)

    logger.info("Parsed %d elements from image", len(elements))
    return elements
