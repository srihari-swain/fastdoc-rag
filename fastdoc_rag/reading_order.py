"""Multi-column reading order detection.

Sorts text blocks into correct reading order for single-column,
double-column, and mixed layouts.
"""

from __future__ import annotations

import logging
from typing import List

logger = logging.getLogger("fastdoc_rag")


def sort_blocks_reading_order(
    blocks: List[dict],
    page_width: float,
    column_count: int = 1,
) -> List[dict]:
    """Sort blocks into natural reading order.

    For single-column: top-to-bottom.
    For multi-column: left column top-to-bottom, then right column top-to-bottom.
    Full-width blocks (spanning both columns) are placed by their y-position.
    """
    if not blocks or column_count <= 1:
        return sorted(blocks, key=lambda b: (b.get("bbox", (0, 0, 0, 0))[1], b.get("bbox", (0, 0, 0, 0))[0]))

    mid_x = page_width / 2
    margin = page_width * 0.08  # 8% tolerance for column boundary

    left_blocks: List[dict] = []
    right_blocks: List[dict] = []
    full_width: List[dict] = []

    for block in blocks:
        bbox = block.get("bbox", (0, 0, page_width, 0))
        x0, y0, x1, y1 = bbox
        block_width = x1 - x0
        block_center = (x0 + x1) / 2

        # Full-width: spans more than 60% of page width
        if block_width > page_width * 0.6:
            full_width.append(block)
        elif block_center < mid_x - margin:
            left_blocks.append(block)
        elif block_center > mid_x + margin:
            right_blocks.append(block)
        else:
            # Near the middle — assign to closest column
            if block_center < mid_x:
                left_blocks.append(block)
            else:
                right_blocks.append(block)

    # Sort each group by y-position
    key_y = lambda b: b.get("bbox", (0, 0, 0, 0))[1]
    left_blocks.sort(key=key_y)
    right_blocks.sort(key=key_y)
    full_width.sort(key=key_y)

    # Interleave full-width blocks at their y-position
    result: List[dict] = []
    li, ri, fi = 0, 0, 0

    def next_y(blocks_list: list, idx: int) -> float:
        if idx < len(blocks_list):
            return blocks_list[idx].get("bbox", (0, 0, 0, 0))[1]
        return float("inf")

    # Process left column first, then right, inserting full-width at correct y
    for col_blocks in [left_blocks, right_blocks]:
        ci = 0
        while ci < len(col_blocks) or fi < len(full_width):
            col_y = next_y(col_blocks, ci)
            fw_y = next_y(full_width, fi)

            if fw_y <= col_y and fi < len(full_width):
                result.append(full_width[fi])
                fi += 1
            elif ci < len(col_blocks):
                result.append(col_blocks[ci])
                ci += 1
            else:
                break

    # Append remaining full-width blocks
    while fi < len(full_width):
        result.append(full_width[fi])
        fi += 1

    return result
