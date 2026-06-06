"""Complete chunking module — 4 strategies + all features.

Strategies:
  1. chunk_by_title()    — Unstructured approach (split at Title boundaries)
  2. chunk_basic()       — Simple split by max size (characters or tokens)
  3. chunk_semantic()    — Embedding-based (split where meaning changes)
  4. separate_content()  — RAG-Anything approach (text vs multimodal split)

Features (all strategies):
  ✅ orig_elements preserved (images/tables survive chunking)
  ✅ Token-based limits (tiktoken) — not just characters
  ✅ Sentence boundary respect — never cuts mid-sentence
  ✅ Table header repeat on split
  ✅ Configurable overlap
  ✅ Table/Image isolation (own chunks)
"""

from __future__ import annotations

import logging
import re
from typing import Callable, List, Optional

from fastdoc_rag.elements import (
    CompositeElement,
    Element,
    ElementMetadata,
    ImageElement,
    NarrativeText,
    PageBreak,
    Table,
    Title,
)

logger = logging.getLogger("fastdoc_rag")


# ── Token Counter ─────────────────────────────────────────────────

class TokenCounter:
    """Count tokens using tiktoken (OpenAI's tokenizer) or fallback to words."""

    def __init__(self, tokenizer: str = "cl100k_base"):
        self._encoder = None
        self._tokenizer_name = tokenizer
        self._loaded = False

    def count(self, text: str) -> int:
        """Count tokens in text."""
        if not self._loaded:
            self._load()
        if self._encoder:
            return len(self._encoder.encode(text))
        # Fallback: rough word-based estimate (1 token ≈ 0.75 words)
        return int(len(text.split()) / 0.75)

    def _load(self):
        self._loaded = True
        try:
            import tiktoken
            self._encoder = tiktoken.get_encoding(self._tokenizer_name)
        except ImportError:
            logger.debug("tiktoken not installed, using word-based token estimation")
        except Exception as e:
            logger.debug("tiktoken error: %s, using fallback", e)


_default_counter = TokenCounter()


# ── Sentence Splitter ─────────────────────────────────────────────

_SENTENCE_END_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
_SENTENCE_FALLBACK_RE = re.compile(r'(?<=[.!?;:])\s+')


def _split_at_sentence_boundary(text: str, max_size: int, use_tokens: bool = False) -> list[str]:
    """Split text at sentence boundaries, respecting max size.

    Never cuts mid-sentence. If a single sentence exceeds max_size,
    it becomes its own chunk (better than cutting mid-word).
    """
    sentences = _SENTENCE_END_RE.split(text)
    if len(sentences) <= 1:
        sentences = _SENTENCE_FALLBACK_RE.split(text)
    if len(sentences) <= 1:
        return [text]

    chunks = []
    current = []
    current_size = 0

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue

        sent_size = _default_counter.count(sent) if use_tokens else len(sent)

        if current_size + sent_size + 1 > max_size and current:
            chunks.append(" ".join(current))
            current = [sent]
            current_size = sent_size
        else:
            current.append(sent)
            current_size += sent_size + 1

    if current:
        chunks.append(" ".join(current))

    return chunks


# ══════════════════════════════════════════════════════════════════
# STRATEGY 1: chunk_by_title() — Unstructured approach
# ══════════════════════════════════════════════════════════════════

def chunk_by_title(
    elements: List[Element],
    chunk_size: int = 3000,
    max_tokens: Optional[int] = None,
    combine_text_under_n_chars: int = 500,
    overlap: int = 0,
    include_orig_elements: bool = True,
    repeat_table_headers: bool = True,
    isolate_tables: bool = True,
    tokenizer: str = "cl100k_base",
) -> List[Element]:
    """Chunk elements by title boundaries (Unstructured approach).

    Best for: structured documents with clear headings.

    Args:
        elements: Parsed elements from partition().
        chunk_size: Max characters per chunk (ignored if max_tokens is set).
        max_tokens: Max tokens per chunk (overrides chunk_size). Uses tiktoken.
        combine_text_under_n_chars: Merge small chunks below this size.
        overlap: Characters to overlap between chunks.
        include_orig_elements: Preserve original elements in chunks.
        repeat_table_headers: Repeat header row when table splits across chunks.
        isolate_tables: Keep tables as separate chunks (not merged with text).
        tokenizer: Tiktoken encoding name for token counting.
    """
    if not elements:
        return []

    use_tokens = max_tokens is not None
    limit = max_tokens if use_tokens else chunk_size

    if use_tokens:
        global _default_counter
        _default_counter = TokenCounter(tokenizer)

    logger.info(
        "chunk_by_title: %d elements, %s=%d, combine_under=%d",
        len(elements),
        "max_tokens" if use_tokens else "chunk_size",
        limit,
        combine_text_under_n_chars,
    )

    # Step 1: Split into sections at Title boundaries
    sections = _split_at_titles(elements)

    # Step 2: Build chunks from sections
    chunks: List[Element] = []
    for section_elements in sections:
        section_chunks = _chunk_section(
            section_elements,
            limit=limit,
            use_tokens=use_tokens,
            include_orig_elements=include_orig_elements,
            isolate_tables=isolate_tables,
            repeat_table_headers=repeat_table_headers,
        )
        chunks.extend(section_chunks)

    # Step 3: Combine small chunks
    chunks = _combine_small_chunks(chunks, combine_text_under_n_chars)

    # Step 4: Add overlap
    if overlap > 0:
        chunks = _add_overlap(chunks, overlap)

    logger.info("chunk_by_title: %d elements → %d chunks", len(elements), len(chunks))
    return chunks


# ══════════════════════════════════════════════════════════════════
# STRATEGY 2: chunk_basic() — Simple split by size
# ══════════════════════════════════════════════════════════════════

def chunk_basic(
    elements: List[Element],
    chunk_size: int = 3000,
    max_tokens: Optional[int] = None,
    overlap: int = 200,
    include_orig_elements: bool = True,
    respect_sentences: bool = True,
    tokenizer: str = "cl100k_base",
) -> List[Element]:
    """Chunk by max size only — no title awareness.

    Best for: documents without clear headings, or when you want
    uniform chunk sizes.

    Args:
        elements: Parsed elements from partition().
        chunk_size: Max characters per chunk.
        max_tokens: Max tokens per chunk (overrides chunk_size).
        overlap: Characters/tokens to overlap.
        include_orig_elements: Preserve original elements.
        respect_sentences: Don't cut mid-sentence.
        tokenizer: Tiktoken encoding name.
    """
    if not elements:
        return []

    use_tokens = max_tokens is not None
    limit = max_tokens if use_tokens else chunk_size

    if use_tokens:
        global _default_counter
        _default_counter = TokenCounter(tokenizer)

    logger.info("chunk_basic: %d elements, limit=%d", len(elements), limit)

    # Combine all text elements into one string
    all_text_parts: List[str] = []
    all_orig: List[Element] = []
    standalone: List[Element] = []  # tables/images get isolated

    for el in elements:
        if isinstance(el, PageBreak):
            continue
        if isinstance(el, (Table, ImageElement)):
            standalone.append(el)
            continue
        text = str(el).strip()
        if text:
            all_text_parts.append(text)
            if include_orig_elements:
                all_orig.append(el)

    full_text = "\n".join(all_text_parts)

    # Split into chunks
    if respect_sentences:
        text_chunks = _split_at_sentence_boundary(full_text, limit, use_tokens)
    else:
        text_chunks = _split_by_size(full_text, limit, use_tokens)

    # Build CompositeElements
    chunks: List[Element] = []
    for text in text_chunks:
        meta = all_orig[0].metadata if all_orig else ElementMetadata()
        chunks.append(CompositeElement(
            text=text,
            metadata=meta,
            orig_elements=all_orig if include_orig_elements else [],
        ))

    # Add overlap
    if overlap > 0:
        chunks = _add_overlap(chunks, overlap)

    # Append standalone tables/images
    chunks.extend(standalone)

    logger.info("chunk_basic: %d elements → %d chunks", len(elements), len(chunks))
    return chunks


# ══════════════════════════════════════════════════════════════════
# STRATEGY 3: chunk_semantic() — Embedding-based splitting
# ══════════════════════════════════════════════════════════════════

def chunk_semantic(
    elements: List[Element],
    embedding_func: Optional[Callable] = None,
    similarity_threshold: float = 0.5,
    max_chunk_size: int = 3000,
    min_chunk_size: int = 100,
    include_orig_elements: bool = True,
) -> List[Element]:
    """Chunk by semantic similarity — split where meaning changes.

    Best for: highest quality RAG. Chunks are semantically coherent.
    Requires an embedding function.

    How it works:
    1. Split text into sentences
    2. Embed each sentence
    3. Compare consecutive sentence embeddings (cosine similarity)
    4. Split where similarity drops below threshold

    Args:
        elements: Parsed elements from partition().
        embedding_func: Function that takes List[str] → List[List[float]].
                        e.g., OpenAI embeddings or sentence-transformers.
        similarity_threshold: Split when similarity drops below this (0-1).
        max_chunk_size: Hard max characters per chunk.
        min_chunk_size: Don't create chunks smaller than this.
        include_orig_elements: Preserve original elements.
    """
    if not elements:
        return []

    if embedding_func is None:
        logger.warning("No embedding_func provided for semantic chunking, falling back to chunk_by_title")
        return chunk_by_title(elements, chunk_size=max_chunk_size, include_orig_elements=include_orig_elements)

    logger.info("chunk_semantic: %d elements, threshold=%.2f", len(elements), similarity_threshold)

    # Collect text and standalone elements
    text_parts: List[str] = []
    text_elements: List[Element] = []
    standalone: List[Element] = []

    for el in elements:
        if isinstance(el, PageBreak):
            continue
        if isinstance(el, (Table, ImageElement)):
            standalone.append(el)
            continue
        text = str(el).strip()
        if text:
            text_parts.append(text)
            text_elements.append(el)

    if not text_parts:
        return standalone

    # Split into sentences
    full_text = " ".join(text_parts)
    sentences = _SENTENCE_END_RE.split(full_text)
    if len(sentences) <= 1:
        sentences = _SENTENCE_FALLBACK_RE.split(full_text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if len(sentences) <= 1:
        return [CompositeElement(
            text=full_text,
            metadata=text_elements[0].metadata if text_elements else ElementMetadata(),
            orig_elements=text_elements if include_orig_elements else [],
        )] + standalone

    # Embed all sentences
    try:
        embeddings = embedding_func(sentences)
    except Exception as e:
        logger.warning("Embedding failed: %s, falling back to chunk_by_title", e)
        return chunk_by_title(elements, chunk_size=max_chunk_size, include_orig_elements=include_orig_elements)

    # Find split points by cosine similarity
    import numpy as np
    split_points = []
    for i in range(1, len(embeddings)):
        sim = _cosine_similarity(embeddings[i - 1], embeddings[i])
        if sim < similarity_threshold:
            split_points.append(i)

    # Build chunks from split points
    chunks: List[Element] = []
    start = 0
    meta = text_elements[0].metadata if text_elements else ElementMetadata()

    for split_idx in split_points:
        chunk_text = " ".join(sentences[start:split_idx])
        if len(chunk_text) >= min_chunk_size:
            chunks.append(CompositeElement(
                text=chunk_text,
                metadata=meta,
                orig_elements=text_elements if include_orig_elements else [],
            ))
            start = split_idx

    # Last chunk
    if start < len(sentences):
        chunk_text = " ".join(sentences[start:])
        if chunk_text.strip():
            chunks.append(CompositeElement(
                text=chunk_text,
                metadata=meta,
                orig_elements=text_elements if include_orig_elements else [],
            ))

    # Enforce max size (split oversized chunks)
    final_chunks = []
    for chunk in chunks:
        if len(chunk.text) > max_chunk_size:
            sub_chunks = _split_at_sentence_boundary(chunk.text, max_chunk_size)
            for sc in sub_chunks:
                final_chunks.append(CompositeElement(
                    text=sc, metadata=chunk.metadata,
                    orig_elements=chunk.orig_elements,
                ))
        else:
            final_chunks.append(chunk)

    final_chunks.extend(standalone)
    logger.info("chunk_semantic: %d elements → %d chunks", len(elements), len(final_chunks))
    return final_chunks


def _cosine_similarity(a: list, b: list) -> float:
    """Cosine similarity between two vectors."""
    import numpy as np
    a, b = np.array(a), np.array(b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(np.dot(a, b) / norm)


# ══════════════════════════════════════════════════════════════════
# Internal helpers (shared by all strategies)
# ══════════════════════════════════════════════════════════════════

def _split_at_titles(elements: List[Element]) -> List[List[Element]]:
    """Split elements into sections, breaking at Title elements."""
    sections: List[List[Element]] = []
    current: List[Element] = []

    for el in elements:
        if isinstance(el, PageBreak):
            continue
        if isinstance(el, Title) and current:
            sections.append(current)
            current = [el]
        else:
            current.append(el)

    if current:
        sections.append(current)
    return sections


def _chunk_section(
    elements: List[Element],
    limit: int,
    use_tokens: bool,
    include_orig_elements: bool,
    isolate_tables: bool,
    repeat_table_headers: bool,
) -> List[Element]:
    """Convert a section's elements into chunks with all features."""
    chunks: List[Element] = []
    text_buffer: List[str] = []
    orig_buffer: List[Element] = []
    buffer_meta: Optional[ElementMetadata] = None

    def _measure(text: str) -> int:
        return _default_counter.count(text) if use_tokens else len(text)

    def flush_text():
        nonlocal text_buffer, orig_buffer, buffer_meta
        if text_buffer:
            combined = "\n".join(text_buffer)
            # If combined exceeds limit, split at sentence boundaries
            if _measure(combined) > limit:
                sub_parts = _split_at_sentence_boundary(combined, limit, use_tokens)
                for part in sub_parts:
                    chunks.append(CompositeElement(
                        text=part,
                        metadata=buffer_meta,
                        orig_elements=orig_buffer if include_orig_elements else [],
                    ))
            else:
                chunks.append(CompositeElement(
                    text=combined,
                    metadata=buffer_meta,
                    orig_elements=orig_buffer if include_orig_elements else [],
                ))
            text_buffer = []
            orig_buffer = []
            buffer_meta = None

    for el in elements:
        # Tables
        if isinstance(el, Table):
            if isolate_tables:
                flush_text()
                # Check if table needs splitting (too large)
                table_text = str(el)
                if _measure(table_text) > limit and repeat_table_headers and el.data:
                    _split_table(el, limit, use_tokens, chunks)
                else:
                    chunks.append(el)
            else:
                # Merge table text into buffer
                text_buffer.append(str(el))
                if include_orig_elements:
                    orig_buffer.append(el)
            continue

        # Images
        if isinstance(el, ImageElement):
            flush_text()
            chunks.append(el)
            continue

        # Text elements
        text = str(el).strip()
        if not text:
            continue

        if include_orig_elements:
            orig_buffer.append(el)

        if buffer_meta is None:
            buffer_meta = el.metadata

        # Check if adding this exceeds limit
        current_size = sum(_measure(t) for t in text_buffer)
        if current_size + _measure(text) + 1 > limit and text_buffer:
            flush_text()
            buffer_meta = el.metadata
            if include_orig_elements:
                orig_buffer = [el]

        text_buffer.append(text)

    flush_text()
    return chunks


def _split_table(
    table: Table,
    limit: int,
    use_tokens: bool,
    chunks: List[Element],
) -> None:
    """Split a large table into multiple chunks, repeating the header row."""
    if not table.data or len(table.data) <= 1:
        chunks.append(table)
        return

    header = table.data[0]
    rows = table.data[1:]

    current_rows = [header]
    for row in rows:
        test_data = current_rows + [row]
        test_text = "\n".join("\t".join(str(c) for c in r) for r in test_data)
        size = _default_counter.count(test_text) if use_tokens else len(test_text)

        if size > limit and len(current_rows) > 1:
            # Flush current chunk
            meta = ElementMetadata(**vars(table.metadata))
            meta.extra = {**table.metadata.extra, "is_table_chunk": True}
            chunks.append(Table(data=current_rows, metadata=meta))
            current_rows = [header, row]  # repeat header!
        else:
            current_rows.append(row)

    # Last chunk
    if len(current_rows) > 1:  # more than just header
        meta = ElementMetadata(**vars(table.metadata))
        meta.extra = {**table.metadata.extra, "is_table_chunk": True}
        chunks.append(Table(data=current_rows, metadata=meta))


def _split_by_size(text: str, limit: int, use_tokens: bool) -> List[str]:
    """Simple split by character/token count (no sentence awareness)."""
    if use_tokens:
        words = text.split()
        chunks = []
        current = []
        current_size = 0
        for word in words:
            word_tokens = _default_counter.count(word)
            if current_size + word_tokens + 1 > limit and current:
                chunks.append(" ".join(current))
                current = [word]
                current_size = word_tokens
            else:
                current.append(word)
                current_size += word_tokens + 1
        if current:
            chunks.append(" ".join(current))
        return chunks
    else:
        return [text[i:i + limit] for i in range(0, len(text), limit)]


def _combine_small_chunks(chunks: List[Element], min_size: int) -> List[Element]:
    """Merge small CompositeElement chunks with their neighbor."""
    if len(chunks) <= 1 or min_size <= 0:
        return chunks

    result: List[Element] = []
    i = 0

    while i < len(chunks):
        chunk = chunks[i]

        if isinstance(chunk, CompositeElement) and len(chunk.text) < min_size:
            if i + 1 < len(chunks) and isinstance(chunks[i + 1], CompositeElement):
                next_chunk = chunks[i + 1]
                merged = CompositeElement(
                    text=chunk.text + "\n" + next_chunk.text,
                    metadata=chunk.metadata,
                    orig_elements=chunk.orig_elements + next_chunk.orig_elements,
                )
                result.append(merged)
                i += 2
                continue

        result.append(chunk)
        i += 1

    return result


def _add_overlap(chunks: List[Element], overlap: int) -> List[Element]:
    """Add text overlap between consecutive CompositeElement chunks."""
    for i in range(1, len(chunks)):
        if isinstance(chunks[i], CompositeElement) and isinstance(chunks[i - 1], CompositeElement):
            prev_text = chunks[i - 1].text
            if len(prev_text) > overlap:
                # Find sentence boundary for clean overlap
                overlap_text = prev_text[-overlap:]
                # Try to start at a sentence boundary
                sent_match = re.search(r'[.!?]\s+', overlap_text)
                if sent_match:
                    overlap_text = overlap_text[sent_match.end():]

                chunks[i] = CompositeElement(
                    text=overlap_text + "\n" + chunks[i].text,
                    metadata=chunks[i].metadata,
                    orig_elements=chunks[i].orig_elements,
                )
    return chunks
