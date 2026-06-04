"""Document elements — the building blocks of parsed documents.

Every piece of content extracted from a document becomes an Element subclass.
Elements carry text, metadata (page, coordinates, font info), and type identity.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class ElementMetadata:
    """Rich metadata attached to every element."""

    page: int = 0
    filename: str = ""
    filetype: str = ""

    # Bounding box: (x0, y0, x1, y1) in PDF points
    bbox: Optional[tuple[float, float, float, float]] = None
    page_width: float = 0.0
    page_height: float = 0.0

    # Font / style info (set by Style Fingerprinting)
    font_name: str = ""
    font_size: float = 0.0
    is_bold: bool = False
    is_italic: bool = False
    style_role: str = ""  # assigned role: "body", "title_h1", "header", etc.

    # Detection info
    detection_origin: str = ""  # "rule", "yolo", "style_fingerprint"
    detection_confidence: float = 1.0

    # Links
    link_urls: List[str] = field(default_factory=list)

    # Emphasized spans
    emphasized_text_contents: List[str] = field(default_factory=list)
    emphasized_text_tags: List[str] = field(default_factory=list)

    # Extra (extensible)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {}
        for k, v in self.__dict__.items():
            if v or v == 0:  # skip empty strings, empty lists, None
                d[k] = v
        return d

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


class Element:
    """Base element extracted from a document."""

    category: str = "UncategorizedText"

    def __init__(self, text: str = "", metadata: Optional[ElementMetadata] = None) -> None:
        self.id: str = str(uuid.uuid4())
        self.text: str = text
        self.metadata: ElementMetadata = metadata or ElementMetadata()

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        preview = self.text[:60].replace("\n", " ")
        return f"{self.__class__.__name__}(text='{preview}...')"

    def __len__(self) -> int:
        return len(self.text)

    def to_dict(self) -> dict:
        return {
            "type": self.__class__.__name__,
            "element_id": self.id,
            "text": self.text,
            "metadata": self.metadata.to_dict(),
        }

    def set_id_from_hash(self, sequence: int = 0) -> str:
        data = f"{self.text}-{sequence}"
        self.id = hashlib.sha256(data.encode()).hexdigest()[:32]
        return self.id


# ── Text Elements ──────────────────────────────────────────────────

class Title(Element):
    """A heading or title. metadata.extra['level'] holds h1/h2/h3/h4."""
    category = "Title"


class NarrativeText(Element):
    """A paragraph or body text with well-formed sentences."""
    category = "NarrativeText"


class UncategorizedText(Element):
    """Text that doesn't fit a specific category."""
    category = "UncategorizedText"


class Formula(Element):
    """A mathematical formula or equation."""
    category = "Formula"


class CodeSnippet(Element):
    """A block of code."""
    category = "CodeSnippet"


class Address(Element):
    """A physical or mailing address."""
    category = "Address"


class EmailAddress(Element):
    """An email address."""
    category = "EmailAddress"


# ── Structural Elements ───────────────────────────────────────────

class Header(Element):
    """A page or document header (repeated text at top of pages)."""
    category = "Header"


class Footer(Element):
    """A page or document footer (repeated text at bottom of pages)."""
    category = "Footer"


class PageNumber(Element):
    """A page number."""
    category = "PageNumber"


class Footnote(Element):
    """A footnote at the bottom of a page."""
    category = "Footnote"


class FigureCaption(Element):
    """A caption for a figure, table, or chart."""
    category = "FigureCaption"


class PageBreak(Element):
    """Marks a page boundary."""
    category = "PageBreak"

    def __init__(self, metadata: Optional[ElementMetadata] = None) -> None:
        super().__init__(text="", metadata=metadata)


# ── List Elements ──────────────────────────────────────────────────

class ListItem(Element):
    """A numbered or generic list item."""
    category = "ListItem"


class BulletedText(ListItem):
    """A bulleted list item."""
    category = "BulletedText"


# ── Visual Elements ───────────────────────────────────────────────

class ImageElement(Element):
    """An image extracted from the document."""
    category = "Image"

    def __init__(
        self,
        image_bytes: bytes,
        ext: str = "png",
        text: str = "",
        metadata: Optional[ElementMetadata] = None,
    ) -> None:
        super().__init__(text=text, metadata=metadata)
        self.image_bytes = image_bytes
        self.ext = ext

    def to_base64(self) -> str:
        import base64
        return base64.b64encode(self.image_bytes).decode("utf-8")

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            f.write(self.image_bytes)


# ── Table Elements ────────────────────────────────────────────────

class Table(Element):
    """A table with rows and columns."""
    category = "Table"

    def __init__(
        self,
        data: List[List[str]],
        text: str = "",
        metadata: Optional[ElementMetadata] = None,
    ) -> None:
        self.data = data
        if not text:
            text = "\n".join("\t".join(str(c) for c in row) for row in data)
        super().__init__(text=text, metadata=metadata)

    def to_html(self) -> str:
        html = "<table>\n"
        for i, row in enumerate(self.data):
            tag = "th" if i == 0 else "td"
            html += "  <tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in row) + "</tr>\n"
        html += "</table>"
        return html

    def to_dataframe(self):
        import pandas as pd
        if len(self.data) > 1:
            return pd.DataFrame(self.data[1:], columns=self.data[0])
        return pd.DataFrame(self.data)


# ── Composite Elements (produced by chunking) ─────────────────────

class CompositeElement(Element):
    """A chunk formed by combining multiple elements.

    Preserves references to original elements via `orig_elements`,
    so images and tables survive chunking.
    """
    category = "CompositeElement"

    def __init__(
        self,
        text: str = "",
        metadata: Optional[ElementMetadata] = None,
        orig_elements: Optional[List[Element]] = None,
    ) -> None:
        super().__init__(text=text, metadata=metadata)
        self.orig_elements: List[Element] = orig_elements or []

    def get_tables(self) -> List[Table]:
        """Get all Table elements that were merged into this chunk."""
        return [el for el in self.orig_elements if isinstance(el, Table)]

    def get_images(self) -> List[ImageElement]:
        """Get all ImageElement elements that were merged into this chunk."""
        return [el for el in self.orig_elements if isinstance(el, ImageElement)]

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["orig_elements"] = [el.to_dict() for el in self.orig_elements]
        return d
