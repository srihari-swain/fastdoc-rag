"""Style Fingerprinting Engine — the core innovation of FastDoc-RAG.

Scans the entire document to build a font/style profile, then assigns
roles (body, title, header, footer, caption, code, footnote) based on
statistical analysis rather than per-block heuristics.

This beats Unstructured's approach because it learns each document's
own conventions instead of using hardcoded thresholds.
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import fitz

logger = logging.getLogger("fastdoc_rag")


# ── Data Structures ───────────────────────────────────────────────

@dataclass
class StyleKey:
    """Unique identifier for a font style."""
    font: str
    size: float       # rounded to 0.5pt
    bold: bool
    italic: bool

    def __hash__(self) -> int:
        return hash((self.font, self.size, self.bold, self.italic))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StyleKey):
            return False
        return (self.font, self.size, self.bold, self.italic) == (
            other.font, other.size, other.bold, other.italic
        )

    @property
    def is_monospace(self) -> bool:
        return any(
            m in self.font.lower()
            for m in ("mono", "courier", "consolas", "menlo", "code", "inconsolata")
        )


@dataclass
class StyleCluster:
    """Statistics for a group of text spans sharing the same style."""
    key: StyleKey
    total_chars: int = 0
    total_spans: int = 0
    text_lengths: List[int] = field(default_factory=list)
    y_positions: List[float] = field(default_factory=list)  # ratio 0-1
    x_positions: List[float] = field(default_factory=list)  # ratio 0-1
    pages: List[int] = field(default_factory=list)
    texts: List[str] = field(default_factory=list)  # for repeated text detection

    @property
    def avg_text_length(self) -> float:
        return sum(self.text_lengths) / len(self.text_lengths) if self.text_lengths else 0

    @property
    def avg_y_ratio(self) -> float:
        return sum(self.y_positions) / len(self.y_positions) if self.y_positions else 0.5

    def at_page_edges(self, threshold: float = 0.08) -> bool:
        """Check if most spans appear at top or bottom of pages."""
        if not self.y_positions:
            return False
        edge_count = sum(1 for y in self.y_positions if y < threshold or y > (1 - threshold))
        return edge_count / len(self.y_positions) > 0.7

    def at_top(self, threshold: float = 0.08) -> bool:
        if not self.y_positions:
            return False
        top_count = sum(1 for y in self.y_positions if y < threshold)
        return top_count / len(self.y_positions) > 0.7

    def at_bottom(self, threshold: float = 0.08) -> bool:
        if not self.y_positions:
            return False
        bottom_count = sum(1 for y in self.y_positions if y > (1 - threshold))
        return bottom_count / len(self.y_positions) > 0.7


@dataclass
class RepeatedText:
    """Text that appears identically on multiple pages at similar positions."""
    text: str
    page_count: int
    avg_y_ratio: float


@dataclass
class DocumentProfile:
    """Complete style profile for a document."""
    clusters: Dict[StyleKey, StyleCluster] = field(default_factory=dict)
    roles: Dict[StyleKey, str] = field(default_factory=dict)
    body_style: Optional[StyleKey] = None
    body_size: float = 12.0
    repeated_texts: Dict[str, RepeatedText] = field(default_factory=dict)
    page_count: int = 0
    column_count: int = 1  # 1 = single column, 2 = double, etc.


# ── Scanner ───────────────────────────────────────────────────────

def scan_document(doc: fitz.Document) -> DocumentProfile:
    """Phase 1 & 2: Scan entire document and build style profile.

    This is the core of Style Fingerprinting:
    1. Collect every span's font/size/position across all pages
    2. Cluster by style key
    3. Detect repeated text (headers/footers)
    4. Assign roles by statistics
    """
    profile = DocumentProfile(page_count=len(doc))
    clusters: Dict[StyleKey, StyleCluster] = {}

    # Track text occurrences across pages for repeated text detection
    text_pages: Dict[str, Dict[str, list]] = defaultdict(lambda: {"pages": [], "y_ratios": []})

    logger.debug("Scanning %d pages for style fingerprinting", len(doc))

    for page_num, page in enumerate(doc):
        page_height = page.rect.height
        page_width = page.rect.width
        if page_height == 0 or page_width == 0:
            continue

        blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]

        for block in blocks:
            if "lines" not in block:
                continue

            for line in block["lines"]:
                for span in line["spans"]:
                    text = span["text"].strip()
                    if not text:
                        continue

                    flags = span.get("flags", 0)
                    is_bold = bool(flags & (1 << 4)) or "Bold" in span.get("font", "")
                    is_italic = bool(flags & (1 << 1)) or "Italic" in span.get("font", "")

                    key = StyleKey(
                        font=span["font"],
                        size=round(span["size"] * 2) / 2,  # round to 0.5pt
                        bold=is_bold,
                        italic=is_italic,
                    )

                    if key not in clusters:
                        clusters[key] = StyleCluster(key=key)
                    c = clusters[key]
                    c.total_chars += len(text)
                    c.total_spans += 1
                    c.text_lengths.append(len(text))
                    c.y_positions.append(span["origin"][1] / page_height)
                    c.x_positions.append(span["origin"][0] / page_width)
                    c.pages.append(page_num)

                    # Track block-level text for repeated text detection
                    # Only track short texts (likely headers/footers)
                    block_text = _extract_block_text(block)
                    if block_text and len(block_text) < 80:
                        y_ratio = block["bbox"][1] / page_height
                        entry = text_pages[block_text]
                        if page_num not in entry["pages"]:
                            entry["pages"].append(page_num)
                            entry["y_ratios"].append(y_ratio)

    profile.clusters = clusters

    # Detect repeated text (appears on 3+ pages)
    min_repeat_pages = min(3, max(2, profile.page_count // 3))
    for text, info in text_pages.items():
        if len(info["pages"]) >= min_repeat_pages:
            avg_y = sum(info["y_ratios"]) / len(info["y_ratios"])
            profile.repeated_texts[text] = RepeatedText(
                text=text,
                page_count=len(info["pages"]),
                avg_y_ratio=avg_y,
            )

    # Detect column layout
    profile.column_count = _detect_columns(doc)

    # Assign roles
    _assign_roles(profile)

    logger.info(
        "Style profile: %d clusters, body=%.1fpt, %d repeated texts, %d columns",
        len(profile.clusters),
        profile.body_size,
        len(profile.repeated_texts),
        profile.column_count,
    )

    return profile


# ── Role Assignment ───────────────────────────────────────────────

def _assign_roles(profile: DocumentProfile) -> None:
    """Phase 2: Assign a role to each style cluster based on statistics."""
    clusters = profile.clusters
    if not clusters:
        return

    # Rule 1: BODY = most frequent style by character count
    body_key = max(clusters, key=lambda k: clusters[k].total_chars)
    profile.body_style = body_key
    profile.body_size = body_key.size
    body_size = body_key.size

    roles: Dict[StyleKey, str] = {}
    roles[body_key] = "body"

    # Collect title candidates (larger or bold)
    title_candidates: List[Tuple[StyleKey, float]] = []

    for key, cluster in clusters.items():
        if key == body_key:
            continue

        size_ratio = key.size / body_size if body_size > 0 else 1.0
        avg_len = cluster.avg_text_length

        # Rule 2: HEADER — repeated text at top of pages
        # (This trumps other rules — repeated text is the strongest signal)
        is_repeated_header = False
        is_repeated_footer = False
        for rt in profile.repeated_texts.values():
            if rt.avg_y_ratio < 0.1:
                is_repeated_header = True
            elif rt.avg_y_ratio > 0.9:
                is_repeated_footer = True

        if cluster.at_top(0.08) and size_ratio < 0.95 and avg_len < 80:
            roles[key] = "header"
            continue

        if cluster.at_bottom(0.08) and avg_len < 80:
            # Check if it's a page number
            if avg_len < 10 and cluster.total_spans >= profile.page_count * 0.5:
                roles[key] = "page_number"
            elif size_ratio < 0.95:
                roles[key] = "footer"
            else:
                roles[key] = "footnote"
            continue

        # Rule 3: CODE — monospace font
        if key.is_monospace:
            roles[key] = "code"
            continue

        # Rule 4: TITLE — larger than body OR bold + short text
        if size_ratio > 1.15 and avg_len < 200:
            title_candidates.append((key, key.size))
            continue

        if size_ratio >= 0.95 and key.bold and avg_len < 150 and not body_key.bold:
            title_candidates.append((key, key.size))
            continue

        # Rule 5: CAPTION — smaller than body + short
        if size_ratio < 0.92 and avg_len < 120:
            roles[key] = "caption"
            continue

        # Rule 6: FOOTNOTE — smaller + at bottom area (but not page edge)
        if size_ratio < 0.88 and cluster.avg_y_ratio > 0.75:
            roles[key] = "footnote"
            continue

        # Rule 7: Default — body text
        roles[key] = "body"

    # Rank title candidates by font size → h1, h2, h3, h4
    title_candidates.sort(key=lambda x: x[1], reverse=True)
    for i, (key, _) in enumerate(title_candidates):
        level = min(i + 1, 4)
        roles[key] = f"title_h{level}"

    profile.roles = roles

    logger.debug("Roles assigned: %s", {str(k.font)[:20]: v for k, v in roles.items()})


# ── Block Classification ─────────────────────────────────────────

# Patterns for content-based overrides
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
_CAPTION_RE = re.compile(
    r"^(Fig(ure)?|Table|Chart|Diagram|Image|Exhibit|Scheme|Algorithm)\s*[\d.:]+",
    re.IGNORECASE,
)
_FORMULA_CHARS = set("=∑∫∏√∞±≤≥≠∂∇∈∉⊂⊃∪∩αβγδεθλμσφψω")
_BULLET_RE = re.compile(r"^[\u2022\u2023\u25E6\u2043\u2219•‣◦⁃∙\-\*]\s")
_NUMBERED_RE = re.compile(r"^\d{1,3}[.)]\s")
_PAGE_NUM_RE = re.compile(r"^(page\s*)?\d+(\s*of\s*\d+)?$", re.IGNORECASE)


def classify_block(
    block: dict,
    profile: DocumentProfile,
    page_height: float,
    page_width: float,
) -> Tuple[str, str, StyleKey | None]:
    """Classify a single text block using style role + position + content.

    Returns: (element_type, text, dominant_style_key)
    """
    text = _extract_block_text(block)
    if not text:
        return "skip", "", None

    # Get dominant style of this block
    dominant_key = _get_dominant_style(block)
    role = profile.roles.get(dominant_key, "body") if dominant_key else "body"
    bbox = block.get("bbox", (0, 0, page_width, page_height))

    y_top_ratio = bbox[1] / page_height if page_height > 0 else 0
    y_bottom_ratio = bbox[3] / page_height if page_height > 0 else 1

    # ── Check repeated text (strongest signal for header/footer) ──
    if text in profile.repeated_texts:
        rt = profile.repeated_texts[text]
        if rt.avg_y_ratio < 0.12:
            return "header", text, dominant_key
        elif rt.avg_y_ratio > 0.88:
            if _PAGE_NUM_RE.match(text.strip()):
                return "page_number", text, dominant_key
            return "footer", text, dominant_key

    # ── Content-based overrides (trump style role) ──

    # Page number: short numeric at very bottom
    if y_bottom_ratio > 0.93 and len(text) < 12:
        if _PAGE_NUM_RE.match(text.strip()):
            return "page_number", text, dominant_key

    # Email
    if _EMAIL_RE.search(text) and len(text) < 120:
        return "email", text, dominant_key

    # Figure/Table caption
    if _CAPTION_RE.match(text):
        return "caption", text, dominant_key

    # Bulleted list
    if _BULLET_RE.match(text):
        return "bulleted_list", text, dominant_key

    # Numbered list
    if _NUMBERED_RE.match(text):
        return "list_item", text, dominant_key

    # Formula (math-heavy short text)
    if len(text) < 200:
        math_count = sum(1 for c in text if c in _FORMULA_CHARS)
        if math_count >= 3:
            return "formula", text, dominant_key

    # ── Style-based role (from fingerprinting) ──
    if role.startswith("title"):
        return "title", text, dominant_key
    if role == "header":
        return "header", text, dominant_key
    if role == "footer":
        return "footer", text, dominant_key
    if role == "page_number":
        return "page_number", text, dominant_key
    if role == "footnote":
        return "footnote", text, dominant_key
    if role == "caption":
        return "caption", text, dominant_key
    if role == "code":
        return "code", text, dominant_key

    # ── Default: narrative text ──
    return "text", text, dominant_key


# ── Helpers ───────────────────────────────────────────────────────

def _extract_block_text(block: dict) -> str:
    """Extract all text from a block, joining spans."""
    parts = []
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            t = span.get("text", "").strip()
            if t:
                parts.append(t)
    return " ".join(parts)


def _get_dominant_style(block: dict) -> Optional[StyleKey]:
    """Find the most common style in a block (by character count)."""
    style_chars: Dict[StyleKey, int] = {}

    for line in block.get("lines", []):
        for span in line.get("spans", []):
            text = span.get("text", "").strip()
            if not text:
                continue

            flags = span.get("flags", 0)
            is_bold = bool(flags & (1 << 4)) or "Bold" in span.get("font", "")
            is_italic = bool(flags & (1 << 1)) or "Italic" in span.get("font", "")

            key = StyleKey(
                font=span["font"],
                size=round(span["size"] * 2) / 2,
                bold=is_bold,
                italic=is_italic,
            )
            style_chars[key] = style_chars.get(key, 0) + len(text)

    if not style_chars:
        return None
    return max(style_chars, key=style_chars.get)


def _detect_columns(doc: fitz.Document, sample_pages: int = 5) -> int:
    """Detect single vs multi-column layout by analyzing x-position gaps."""
    x_positions: List[float] = []

    for page_num in range(min(sample_pages, len(doc))):
        page = doc[page_num]
        page_width = page.rect.width
        if page_width == 0:
            continue

        blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]
        for block in blocks:
            if "lines" not in block:
                continue
            bbox = block.get("bbox", (0, 0, 0, 0))
            # Normalize x center to 0-1
            x_center = (bbox[0] + bbox[2]) / 2 / page_width
            x_positions.append(x_center)

    if len(x_positions) < 10:
        return 1

    # Check if blocks cluster into 2 groups (left half vs right half)
    left = sum(1 for x in x_positions if x < 0.45)
    right = sum(1 for x in x_positions if x > 0.55)
    total = len(x_positions)

    if left > total * 0.3 and right > total * 0.3:
        return 2

    return 1
