"""FastDoc-RAG: Production-grade document parser for RAG pipelines.

Strategies:
    fast    — Style Fingerprinting (rules, ~0.08s/page, ~93% accuracy)
    hi_res  — GOT-OCR-2.0 VLM (3-5s/page CPU, 0.5s/page GPU, ~95% accuracy)
    auto    — Smart routing (fast for text pages, hi_res for scanned)

Install options:
    pip install fastdoc-rag           → fast strategy only (50MB)
    pip install fastdoc-rag[vlm]      → + GOT-OCR hi_res (1.5GB)
    pip install fastdoc-rag[rag]      → + LangChain/FAISS
    pip install fastdoc-rag[all]      → everything
"""

__version__ = "1.0.0"

from fastdoc_rag.elements import (
    Element,
    ElementMetadata,
    Title,
    NarrativeText,
    Table,
    ImageElement,
    Header,
    Footer,
    PageNumber,
    Footnote,
    FigureCaption,
    ListItem,
    BulletedText,
    Formula,
    CodeSnippet,
    CompositeElement,
    PageBreak,
)
from fastdoc_rag.parser import partition, partition_with_content_list
from fastdoc_rag.chunker import chunk_by_title, chunk_basic, chunk_semantic
from fastdoc_rag.cleaners import clean, clean_elements
from fastdoc_rag.file_detect import detect_filetype, FileType
from fastdoc_rag.multimodal import separate_content, process_multimodal_items
from fastdoc_rag.rag import RAGPipeline

__all__ = [
    # Core API
    "partition",
    "partition_with_content_list",
    "chunk_by_title",
    "chunk_basic",
    "chunk_semantic",
    "clean",
    "clean_elements",
    "detect_filetype",
    "separate_content",
    "process_multimodal_items",
    "RAGPipeline",
    # Types
    "FileType",
    "Element",
    "ElementMetadata",
    "Title",
    "NarrativeText",
    "Table",
    "ImageElement",
    "Header",
    "Footer",
    "PageNumber",
    "Footnote",
    "FigureCaption",
    "ListItem",
    "BulletedText",
    "Formula",
    "CodeSnippet",
    "CompositeElement",
    "PageBreak",
]
