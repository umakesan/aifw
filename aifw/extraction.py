"""Document extraction contracts and a deterministic local fixture adapter."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Evidence:
    """A verbatim quote located by document ID and one-based page number."""

    document_id: str
    page: int
    quote: str

    def __post_init__(self) -> None:
        if not self.document_id.strip():
            raise ValueError("Evidence requires a document ID")
        if type(self.page) is not int or self.page < 1:
            raise ValueError("Evidence page must be a positive integer")
        if not self.quote.strip():
            raise ValueError("Evidence requires a source quote")


@dataclass(frozen=True)
class ExtractedField:
    """An extracted string paired with its source evidence."""

    value: str
    evidence: Evidence


class Extractor(Protocol):
    """Extract named fields from a document identified by the caller."""

    def extract(self, document_id: str) -> dict[str, ExtractedField]:
        """Return the document's fields and their evidence."""
        ...


class FixtureExtractor:
    """Return caller-supplied fixture fields without reading files or calling services."""

    def __init__(self, fixtures: Mapping[str, Mapping[str, ExtractedField]]) -> None:
        self._fixtures = {
            document_id: dict(fields) for document_id, fields in fixtures.items()
        }
        for document_id, fields in self._fixtures.items():
            for field_name, field in fields.items():
                if field.evidence.document_id != document_id:
                    raise ValueError(
                        f"Evidence for field {field_name!r} must reference {document_id!r}"
                    )

    def extract(self, document_id: str) -> dict[str, ExtractedField]:
        """Return a fresh field dictionary, or raise KeyError for an unknown ID."""
        return self._fixtures[document_id].copy()
