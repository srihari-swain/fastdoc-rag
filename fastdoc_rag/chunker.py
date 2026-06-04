"""Semantic chunking with orig_elements preservation.

Chunks documents by title boundaries while preserving references to
original elements (images, tables) — so they survive chunking.
This is the key feature that beats Unstructured's approach.
"""

from __future__ import annotations

import logging
from typing import List, Optional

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


def chunk_by_title(
    elements: List[Element],
    chunk_size: int = 3000,
    combine_text_under_n_chars: int = 500,
    overlap: int = 0,
    include_orig_elements: bool = True,
) -> List[Element]:
    """Chunk elements by title boundaries with orig_elements preservation.

    How it works:
    1. Split at every Title element (section boundary)
    2. Within each section, accumulate text until chunk_size
    3. Small chunks (< combine_text_under_n_chars) merge with next
    4. Original elements (images, tables) are preserved in
       CompositeElement.orig_elements for downstream access

    Args:
        elements: List of parsed elements from partition().
        chunk_size: Maximum characters per chunk.
        combine_text_under_n_chars: Merge chunks smaller than this.
        overlap: Number of characters to overlap between chunks.
        include_orig_elements: Preserve original elements in chunks.

    Returns:
        List of CompositeElement (with text + orig_elements), Table,
        and ImageElement objects.
    """
    if not elements:
        return []

    logger.info(
        "Chunking %d elements (chunk_size=%d, combine_under=%d)",
        len(elements), chunk_size, combine_text_under_n_chars,
    )

    # Step 1: Split into sections at Title boundaries
    sections = _split_at_titles(elements)

    # Step 2: Build chunks from sections
    chunks: List[Element] = []

    for section_elements in sections:
        section_chunks = _chunk_section(
            section_elements,
            chunk_size=chunk_size,
            include_orig_elements=include_orig_elements,
        )
        chunks.extend(section_chunks)

    # Step 3: Combine small chunks
    chunks = _combine_small_chunks(chunks, combine_text_under_n_chars)

    # Step 4: Add overlap
    if overlap > 0:
        chunks = _add_overlap(chunks, overlap)

    logger.info("Created %d chunks from %d elements", len(chunks), len(elements))
    return chunks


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
    chunk_size: int,
    include_orig_elements: bool,
) -> List[Element]:
    """Convert a section's elements into chunks.

    - Tables and Images become standalone chunks (not merged into text)
    - Text elements accumulate until chunk_size, then flush
    - All original elements are tracked in orig_elements
    """
    chunks: List[Element] = []
    text_buffer: List[str] = []
    orig_buffer: List[Element] = []
    buffer_meta: Optional[ElementMetadata] = None

    def flush_text():
        nonlocal text_buffer, orig_buffer, buffer_meta
        if text_buffer:
            combined_text = "\n".join(text_buffer)
            chunk = CompositeElement(
                text=combined_text,
                metadata=buffer_meta,
                orig_elements=orig_buffer if include_orig_elements else [],
            )
            chunks.append(chunk)
            text_buffer = []
            orig_buffer = []
            buffer_meta = None

    for el in elements:
        # Tables and Images get their own chunks (not merged into text)
        if isinstance(el, (Table, ImageElement)):
            flush_text()
            chunks.append(el)
            continue

        # Text-type elements accumulate
        text = str(el)
        if not text.strip():
            continue

        # Track original elements
        if include_orig_elements:
            orig_buffer.append(el)

        # Set metadata from first element in buffer
        if buffer_meta is None:
            buffer_meta = el.metadata

        # Check if adding this text exceeds chunk_size
        current_len = sum(len(t) for t in text_buffer)
        if current_len + len(text) + 1 > chunk_size and text_buffer:
            flush_text()
            buffer_meta = el.metadata
            if include_orig_elements:
                orig_buffer = [el]

        text_buffer.append(text)

    flush_text()
    return chunks


def _combine_small_chunks(
    chunks: List[Element],
    min_size: int,
) -> List[Element]:
    """Merge small CompositeElement chunks with their neighbor."""
    if len(chunks) <= 1 or min_size <= 0:
        return chunks

    result: List[Element] = []
    i = 0

    while i < len(chunks):
        chunk = chunks[i]

        # Only combine CompositeElement chunks
        if isinstance(chunk, CompositeElement) and len(chunk.text) < min_size:
            # Try to merge with next CompositeElement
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
                overlap_text = prev_text[-overlap:]
                chunks[i] = CompositeElement(
                    text=overlap_text + "\n" + chunks[i].text,
                    metadata=chunks[i].metadata,
                    orig_elements=chunks[i].orig_elements,
                )
    return chunks
