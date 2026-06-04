"""FastDoc-RAG: Production-grade document parser for RAG pipelines."""

__version__ = "1.0.0"

from fastdoc_rag.elements import (
    Element,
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
from fastdoc_rag.parser import partition
from fastdoc_rag.chunker import chunk_by_title

__all__ = [
    "partition",
    "chunk_by_title",
    "Element",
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
