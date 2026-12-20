"""Typed results and the source locations that support them."""

from typing import Annotated, Any, Generic, Literal, TypeAlias, TypeVar

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    model_validator,
)
from pydantic import Field as Constraint

from quest_framework.extraction import Evidence, ExtractedField

T = TypeVar("T")


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("Value cannot be blank")
    return value


NonEmpty = Annotated[str, AfterValidator(_nonblank)]
PageNumber = Annotated[int, Constraint(strict=True, ge=1)]
Timestamp = Annotated[int, Constraint(strict=True, ge=0)]


class Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Box(Contract):
    x: float
    y: float
    width: float
    height: float

    @model_validator(mode="after")
    def within_page(self) -> "Box":
        if not (
            0 <= self.x < 1
            and 0 <= self.y < 1
            and 0 < self.width <= 1 - self.x + 1e-9
            and 0 < self.height <= 1 - self.y + 1e-9
        ):
            raise ValueError("Box must have a positive area within the page")
        return self


class PageQuote(Contract):
    kind: Literal["page"] = "page"
    document_id: NonEmpty
    page: PageNumber
    quote: NonEmpty


class ImageRegion(Contract):
    kind: Literal["image"] = "image"
    asset_id: NonEmpty
    page: PageNumber = 1
    box: Box
    quote: NonEmpty


class CallMoment(Contract):
    kind: Literal["call"] = "call"
    session_id: NonEmpty
    start_ms: Timestamp
    end_ms: Timestamp
    quote: NonEmpty

    @model_validator(mode="after")
    def ordered(self) -> "CallMoment":
        if self.start_ms >= self.end_ms:
            raise ValueError("A call moment must start before it ends")
        return self


class Passage(Contract):
    kind: Literal["passage"] = "passage"
    source_id: NonEmpty
    passage_id: NonEmpty
    quote: NonEmpty


Proof: TypeAlias = Annotated[
    PageQuote | ImageRegion | CallMoment | Passage, Constraint(discriminator="kind")
]


RawItem: TypeAlias = str | dict[str, str]


class Field(Contract, Generic[T]):
    """A value, the exact source words it came from, and where they are.

    For a single value `raw` is one span. For a list field `raw` holds one
    entry per item in the order of `proofs`: a span, or for a row model one
    span per row property.
    """

    value: T | None = None
    raw: str | tuple[RawItem, ...] | None = None
    status: Literal["found", "cannot_read"]
    proofs: tuple[Proof, ...] = ()
    reason: str | None = None

    @model_validator(mode="after")
    def evidence_required(self) -> "Field[T]":
        if self.status == "found" and (
            self.value is None or self.raw is None or not self.proofs
        ):
            raise ValueError("Found values require their source words and proof")
        if isinstance(self.raw, tuple) and len(self.raw) != len(self.proofs):
            raise ValueError("A list value needs one proof per item")
        if self.status == "cannot_read" and (
            self.value is not None or self.raw is not None or self.proofs
        ):
            raise ValueError("Unreadable fields cannot carry a value or proof")
        return self


class Scope(Contract):
    product_id: NonEmpty
    case_id: NonEmpty


def from_legacy(field: ExtractedField) -> Field[str]:
    source = field.evidence
    return Field[str](
        status="found",
        value=field.value,
        raw=field.value,
        proofs=(
            PageQuote(
                document_id=source.document_id, page=source.page, quote=source.quote
            ),
        ),
    )


def to_legacy(field: Field[Any]) -> ExtractedField:
    """Return the words on the page, not the normalized value."""
    if (
        field.status != "found"
        or not isinstance(field.raw, str)
        or len(field.proofs) != 1
        or not isinstance(field.proofs[0], PageQuote)
    ):
        raise ValueError("Expected a found string with one page quote")
    source = field.proofs[0]
    return ExtractedField(
        field.raw, Evidence(source.document_id, source.page, source.quote)
    )
