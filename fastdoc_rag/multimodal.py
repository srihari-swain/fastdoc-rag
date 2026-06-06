"""Multimodal processor — follows RAG-Anything's flow.

Takes content_list from parsing and processes multimodal items:
1. Separate text from multimodal (images, tables, equations)
2. Generate descriptions for each multimodal item
3. Return structured data ready for knowledge graph insertion

This is the bridge between document parsing and RAG retrieval.
"""

from __future__ import annotations

import base64
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("fastdoc_rag")


def separate_content(
    content_list: List[Dict[str, Any]],
) -> Tuple[str, List[Dict[str, Any]]]:
    """Separate content_list into text and multimodal items.

    Follows RAG-Anything's separate_content() pattern.

    Args:
        content_list: Parsed content from partition_with_content_list().

    Returns:
        (text_content, multimodal_items)
        - text_content: All text joined into one string (for LightRAG insertion)
        - multimodal_items: List of image/table/equation items with index
    """
    text_parts: List[str] = []
    multimodal_items: List[Dict[str, Any]] = []

    for i, item in enumerate(content_list):
        item_type = item.get("type", "")

        if item_type == "text":
            text = item.get("text", "").strip()
            if text:
                level = item.get("text_level", 0)
                if level > 0:
                    text_parts.append(f"{'#' * level} {text}")
                else:
                    text_parts.append(text)

        elif item_type in ("image", "table", "equation", "chart"):
            item["_content_list_index"] = i
            multimodal_items.append(item)

    text_content = "\n\n".join(text_parts)

    logger.info(
        "Separated: %d text blocks, %d multimodal items (%s)",
        len(text_parts),
        len(multimodal_items),
        _count_types(multimodal_items),
    )

    return text_content, multimodal_items


def process_multimodal_items(
    multimodal_items: List[Dict[str, Any]],
    content_list: List[Dict[str, Any]],
    llm_func: Optional[Callable] = None,
    vision_func: Optional[Callable] = None,
) -> List[Dict[str, Any]]:
    """Process multimodal items — generate descriptions + entity info.

    Follows RAG-Anything's _process_multimodal_content() pattern:
    1. For each item, extract surrounding text context
    2. Generate description using LLM/VLM
    3. Extract entity info for knowledge graph

    Args:
        multimodal_items: Items from separate_content().
        content_list: Full content_list (for context extraction).
        llm_func: Function to call LLM (for tables, equations).
        vision_func: Function to call VLM (for images).

    Returns:
        List of processed items with descriptions and entity info.
    """
    processed: List[Dict[str, Any]] = []

    for item in multimodal_items:
        item_type = item.get("type", "")
        page_idx = item.get("page_idx", 0)
        index = item.get("_content_list_index", 0)

        # Extract surrounding context (text from same page)
        context = _extract_context(content_list, page_idx, index)

        # Generate description based on type
        description = ""
        entity_info = {}

        if item_type == "image" and vision_func:
            description, entity_info = _describe_image(item, context, vision_func)

        elif item_type == "table" and llm_func:
            description, entity_info = _describe_table(item, context, llm_func)

        elif item_type == "equation" and llm_func:
            description, entity_info = _describe_equation(item, context, llm_func)

        elif item_type == "chart" and vision_func:
            description, entity_info = _describe_image(item, context, vision_func)

        else:
            # No LLM available — use raw content as description
            description = _fallback_description(item)
            entity_info = {
                "entity_name": f"{item_type.title()} on page {page_idx + 1}",
                "entity_type": item_type,
                "summary": description[:200],
            }

        processed.append({
            **item,
            "description": description,
            "entity_info": entity_info,
            "context": context,
        })

    logger.info("Processed %d multimodal items with descriptions", len(processed))
    return processed


def build_chunks_for_graph(
    processed_items: List[Dict[str, Any]],
    doc_id: str = "",
    file_path: str = "",
) -> List[Dict[str, Any]]:
    """Convert processed multimodal items into chunks for knowledge graph.

    Follows RAG-Anything's Stage 2: format chunks with templates.

    Returns:
        List of chunk dicts ready for LightRAG insertion.
    """
    chunks: List[Dict[str, Any]] = []

    for i, item in enumerate(processed_items):
        item_type = item.get("type", "")
        description = item.get("description", "")
        entity_info = item.get("entity_info", {})
        page_idx = item.get("page_idx", 0)

        # Format chunk content using RAG-Anything templates
        if item_type == "image":
            content = (
                f"Image on page {page_idx + 1}\n"
                f"Description: {description}\n"
            )
        elif item_type == "table":
            table_body = item.get("table_body", "")
            content = (
                f"Table on page {page_idx + 1}\n"
                f"Content:\n{table_body}\n"
                f"Analysis: {description}\n"
            )
        elif item_type == "equation":
            equation_text = item.get("text", "")
            content = (
                f"Equation on page {page_idx + 1}\n"
                f"Formula: {equation_text}\n"
                f"Meaning: {description}\n"
            )
        else:
            content = f"{item_type.title()} on page {page_idx + 1}\n{description}"

        chunks.append({
            "content": content,
            "doc_id": doc_id,
            "file_path": file_path,
            "page_idx": page_idx,
            "is_multimodal": True,
            "original_type": item_type,
            "entity_name": entity_info.get("entity_name", ""),
            "entity_type": entity_info.get("entity_type", item_type),
            "description": description,
        })

    return chunks


# ── Context Extraction ────────────────────────────────────────────

def _extract_context(
    content_list: List[Dict[str, Any]],
    page_idx: int,
    current_index: int,
    window: int = 1,
    max_tokens: int = 500,
) -> str:
    """Extract surrounding text context for a multimodal item.

    Gets text from the same page (± window pages) to give the
    LLM/VLM context about what the image/table is about.
    """
    context_parts: List[str] = []

    for item in content_list:
        if item.get("type") != "text":
            continue

        item_page = item.get("page_idx", -1)
        if abs(item_page - page_idx) > window:
            continue

        text = item.get("text", "").strip()
        if text:
            level = item.get("text_level", 0)
            if level > 0:
                context_parts.append(f"{'#' * level} {text}")
            else:
                context_parts.append(text)

    context = "\n".join(context_parts)

    # Truncate to max_tokens (rough word count)
    words = context.split()
    if len(words) > max_tokens:
        context = " ".join(words[:max_tokens])

    return context


# ── Description Generators ────────────────────────────────────────

def _describe_image(
    item: Dict[str, Any],
    context: str,
    vision_func: Callable,
) -> Tuple[str, Dict]:
    """Send image to VLM for description."""
    image_bytes = item.get("image_bytes", b"")
    if not image_bytes:
        return _fallback_description(item), {"entity_name": "Image", "entity_type": "image", "summary": ""}

    img_b64 = base64.b64encode(image_bytes).decode("utf-8")

    prompt = (
        f"Describe this image from a document.\n"
        f"Context from surrounding text:\n{context[:500]}\n\n"
        f"Provide:\n"
        f"1. A detailed description of what the image shows\n"
        f"2. A short entity name for this image\n"
        f"3. A one-line summary"
    )

    try:
        response = vision_func(
            prompt=prompt,
            image_data=img_b64,
        )
        return response, {
            "entity_name": f"Image (page {item.get('page_idx', 0) + 1})",
            "entity_type": "image",
            "summary": response[:200] if response else "",
        }
    except Exception as e:
        logger.warning("Vision model failed: %s", e)
        return _fallback_description(item), {"entity_name": "Image", "entity_type": "image", "summary": ""}


def _describe_table(
    item: Dict[str, Any],
    context: str,
    llm_func: Callable,
) -> Tuple[str, Dict]:
    """Send table to LLM for analysis."""
    table_body = item.get("table_body", "")

    prompt = (
        f"Analyze this table from a document:\n\n"
        f"{table_body}\n\n"
        f"Context:\n{context[:500]}\n\n"
        f"Provide:\n"
        f"1. What data this table contains\n"
        f"2. Key findings or patterns\n"
        f"3. A short entity name for this table"
    )

    try:
        response = llm_func(prompt=prompt)
        return response, {
            "entity_name": f"Table (page {item.get('page_idx', 0) + 1})",
            "entity_type": "table",
            "summary": response[:200] if response else "",
        }
    except Exception as e:
        logger.warning("LLM failed for table: %s", e)
        return table_body, {"entity_name": "Table", "entity_type": "table", "summary": table_body[:200]}


def _describe_equation(
    item: Dict[str, Any],
    context: str,
    llm_func: Callable,
) -> Tuple[str, Dict]:
    """Send equation to LLM for explanation."""
    equation_text = item.get("text", "")
    equation_format = item.get("text_format", "")

    prompt = (
        f"Explain this mathematical equation:\n\n"
        f"{equation_text}\n"
        f"Format: {equation_format}\n\n"
        f"Context:\n{context[:500]}\n\n"
        f"Provide:\n"
        f"1. What this equation computes\n"
        f"2. What each variable represents\n"
        f"3. A short name for this equation"
    )

    try:
        response = llm_func(prompt=prompt)
        return response, {
            "entity_name": f"Equation (page {item.get('page_idx', 0) + 1})",
            "entity_type": "equation",
            "summary": response[:200] if response else "",
        }
    except Exception as e:
        logger.warning("LLM failed for equation: %s", e)
        return equation_text, {"entity_name": "Equation", "entity_type": "equation", "summary": equation_text[:200]}


def _fallback_description(item: Dict[str, Any]) -> str:
    """Generate a basic description without LLM."""
    item_type = item.get("type", "unknown")
    page = item.get("page_idx", 0) + 1

    if item_type == "table":
        body = item.get("table_body", "")
        return f"Table on page {page}: {body[:300]}"
    elif item_type == "equation":
        text = item.get("text", "")
        return f"Equation on page {page}: {text}"
    elif item_type == "image":
        return f"Image on page {page}"
    else:
        return f"{item_type.title()} on page {page}"


def _count_types(items: List[Dict]) -> str:
    """Count item types for logging."""
    from collections import Counter
    counts = Counter(item.get("type", "unknown") for item in items)
    return ", ".join(f"{c} {t}" for t, c in counts.items())
