"""Read documents and return typed fields with verified source proof."""

from aifw.documents.extraction import (
    DocumentExtractor,
    DocumentType,
    Draft,
    Reader,
    SourceRef,
    extract,
)

__all__ = [
    "DocumentExtractor",
    "DocumentType",
    "Draft",
    "Reader",
    "SourceRef",
    "extract",
]
