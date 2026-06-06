"""Text cleaning functions for RAG pipelines.

Only includes cleaners that actually improve RAG quality.
Unstructured has 22 functions — most are unnecessary.
We keep the 8 that matter.

Usage:
    from fastdoc_rag.cleaners import clean

    # Apply all cleaners at once:
    text = clean(text)

    # Or apply individually:
    text = clean_extra_whitespace(text)
    text = clean_ligatures(text)

    # Apply to elements:
    elements = clean_elements(elements)
"""

from __future__ import annotations

import re
from typing import List, Optional

from fastdoc_rag.elements import Element


# ── Ligature mapping ──────────────────────────────────────────────
# PDF fonts often use ligatures that break text search

_LIGATURES = {
    "\u00e6": "ae",   # æ
    "\u0153": "oe",   # œ
    "\ufb00": "ff",   # ﬀ
    "\ufb01": "fi",   # ﬁ
    "\ufb02": "fl",   # ﬂ
    "\ufb03": "ffi",  # ﬃ
    "\ufb04": "ffl",  # ﬄ
    "\ufb05": "ft",   # ﬅ
    "\ufb06": "st",   # ﬆ
}

# ── Unicode quote mapping ─────────────────────────────────────────
# PDFs encode quotes in many broken ways

_UNICODE_QUOTES = {
    "\x91": "\u2018",   # '
    "\x92": "\u2019",   # '
    "\x93": "\u201c",   # "
    "\x94": "\u201d",   # "
    "\u2018": "'",       # ' → '
    "\u2019": "'",       # ' → '
    "\u201c": '"',       # " → "
    "\u201d": '"',       # " → "
    "\u201e": '"',       # „ → "
    "\u201f": '"',       # ‟ → "
    "\u2039": "'",       # ‹ → '
    "\u203a": "'",       # › → '
    "\u00ab": '"',       # « → "
    "\u00bb": '"',       # » → "
    "\u2033": '"',       # ″ → "
    "\u2032": "'",       # ′ → '
    "\u301d": '"',       # 〝 → "
    "\u301e": '"',       # 〞 → "
    "\uff02": '"',       # ＂ → "
    "\uff07": "'",       # ＇ → '
}

# ── Bullet patterns ───────────────────────────────────────────────

_BULLET_CHARS = "\u2022\u2023\u25e6\u2043\u2219\u25cf\u25cb\u25a0\u25a1\u25aa\u25ab\u2013\u2014"
_BULLET_RE = re.compile(rf"^[{_BULLET_CHARS}\-\*\u00b7]\s*")
_ORDERED_BULLET_RE = re.compile(r"^\d{1,3}[.)]\s+")
_ALPHA_BULLET_RE = re.compile(r"^[a-zA-Z][.)]\s+")


# ── Individual Cleaners ───────────────────────────────────────────

def clean_extra_whitespace(text: str) -> str:
    """Collapse multiple spaces, tabs, non-breaking spaces, and newlines.

    "Hello   world\\n\\n  foo" → "Hello world foo"
    """
    text = text.replace("\xa0", " ")     # non-breaking space → space
    text = text.replace("\t", " ")       # tab → space
    text = re.sub(r"\s*\n\s*\n\s*", "\n", text)  # collapse multiple newlines
    text = re.sub(r"[ ]{2,}", " ", text)          # collapse multiple spaces
    text = re.sub(r"\n[ ]+", "\n", text)          # strip leading spaces after newline
    return text.strip()


def clean_ligatures(text: str) -> str:
    """Replace typographic ligatures with standard characters.

    "ﬁnd the ﬂow" → "find the flow"
    """
    for lig, replacement in _LIGATURES.items():
        if lig in text:
            text = text.replace(lig, replacement)
    return text


def clean_unicode_quotes(text: str) -> str:
    """Normalize unicode/smart quotes to ASCII quotes.

    "\\u201chello\\u201d" → '"hello"'
    """
    for old, new in _UNICODE_QUOTES.items():
        if old in text:
            text = text.replace(old, new)
    return text


def clean_bullets(text: str) -> str:
    """Remove leading bullet characters.

    "• First item" → "First item"
    "- Second item" → "Second item"
    """
    return _BULLET_RE.sub("", text)


def clean_ordered_bullets(text: str) -> str:
    """Remove leading numbered/lettered prefixes.

    "1. First item" → "First item"
    "a) Second item" → "Second item"
    """
    text = _ORDERED_BULLET_RE.sub("", text)
    text = _ALPHA_BULLET_RE.sub("", text)
    return text


def clean_non_ascii(text: str) -> str:
    """Remove non-ASCII characters. Use carefully — removes accented chars too.

    "café résumé" → "caf rsum"
    """
    return text.encode("ascii", "ignore").decode("ascii")


def clean_dashes(text: str) -> str:
    """Replace en-dash and em-dash with regular hyphen.

    "2020–2024" → "2020-2024"
    """
    text = text.replace("\u2013", "-")  # en-dash
    text = text.replace("\u2014", "-")  # em-dash
    return text


def group_broken_paragraphs(text: str) -> str:
    """Rejoin lines broken by PDF extraction into proper paragraphs.

    Lines separated by single newline → joined with space.
    Lines separated by double newline → kept as paragraph break.

    "The quick brown\\nfox jumps over\\n\\nNew paragraph" →
    "The quick brown fox jumps over\\n\\nNew paragraph"
    """
    paragraphs = re.split(r"\n\s*\n", text)
    result = []
    for para in paragraphs:
        # Join single-newline-separated lines within a paragraph
        lines = para.split("\n")
        joined = " ".join(line.strip() for line in lines if line.strip())
        if joined:
            result.append(joined)
    return "\n\n".join(result)


# ── Composite Cleaner ─────────────────────────────────────────────

def clean(
    text: str,
    extra_whitespace: bool = True,
    ligatures: bool = True,
    unicode_quotes: bool = True,
    bullets: bool = False,          # off by default (may remove intentional bullets)
    broken_paragraphs: bool = False, # off by default (may break formatting)
    dashes: bool = False,           # off by default (may change meaning)
    non_ascii: bool = False,        # off by default (removes accented chars)
) -> str:
    """Apply multiple cleaners in the correct order.

    Default (safe for all documents):
        clean(text) → whitespace + ligatures + quotes

    Aggressive:
        clean(text, bullets=True, broken_paragraphs=True)
    """
    if ligatures:
        text = clean_ligatures(text)
    if unicode_quotes:
        text = clean_unicode_quotes(text)
    if non_ascii:
        text = clean_non_ascii(text)
    if bullets:
        text = clean_bullets(text)
    if dashes:
        text = clean_dashes(text)
    if broken_paragraphs:
        text = group_broken_paragraphs(text)
    if extra_whitespace:
        text = clean_extra_whitespace(text)
    return text


# ── Element-level cleaning ────────────────────────────────────────

def clean_elements(
    elements: List[Element],
    extra_whitespace: bool = True,
    ligatures: bool = True,
    unicode_quotes: bool = True,
    bullets: bool = False,
    broken_paragraphs: bool = False,
    dashes: bool = False,
    non_ascii: bool = False,
) -> List[Element]:
    """Apply cleaning to all elements in-place. Returns the same list."""
    for el in elements:
        el.text = clean(
            el.text,
            extra_whitespace=extra_whitespace,
            ligatures=ligatures,
            unicode_quotes=unicode_quotes,
            bullets=bullets,
            broken_paragraphs=broken_paragraphs,
            dashes=dashes,
            non_ascii=non_ascii,
        )
    return elements
